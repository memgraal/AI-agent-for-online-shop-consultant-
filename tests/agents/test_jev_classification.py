import asyncio
import json
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from app.agents import faq_analyzer
from app.enums import FAQCategory
from app.agents.faq_schemas import (
    FAQAnalysisDraft,
    FAQClusterDraft,
    FAQTextClusterDraft,
    FAQTextDraft,
    FAQCategoryAssignment,
    JEvClassificationDraft,
)
from app.schemas.content.faq import FAQQuestionInput
from app.services.knowledge import faq_analysis


class FakeStructuredModel:
    def __init__(self, result: Any):
        self.result = result
        self.schema = None
        self.method = None
        self.messages = None
        self.max_tokens = None

    def with_structured_output(self, schema, *, method):
        self.schema = schema
        self.method = method
        return self

    async def ainvoke(self, messages, *, max_tokens) -> Any:
        self.messages = messages
        self.max_tokens = max_tokens
        return self.result


@pytest.mark.asyncio
async def test_jev_classifies_categories_and_chat_model_writes_faq_text(monkeypatch):
    jev_draft = JEvClassificationDraft(assignments=[
        FAQCategoryAssignment(source_index=1, category=FAQCategory.DELIVERY),
        FAQCategoryAssignment(source_index=2, category=FAQCategory.WARRANTY),
    ])
    text_draft = FAQTextDraft(
        summary="Частые вопросы о доставке",
        clusters=[FAQTextClusterDraft(
            source_indexes=[1, 2],
            normalized_question="Как получить помощь с заказом?",
            faq_score=81,
            rationale="Обобщённый текст подготовлен основной моделью.",
            answer="Проверьте статус заказа в личном кабинете.",
        )],
    )
    chat_model = FakeStructuredModel(text_draft)

    classified_questions = []

    async def fake_classify_faq_questions(questions):
        classified_questions.extend(questions)
        return jev_draft

    monkeypatch.setattr(faq_analyzer, "classify_faq_questions", fake_classify_faq_questions)
    monkeypatch.setattr(faq_analyzer, "create_chat_model", lambda: chat_model)

    result = await faq_analyzer.build_faq_analyzer().ainvoke(
        {
            "input_text": json.dumps([
                {"index": 1, "question": "Где мой заказ?"},
                {"index": 2, "question": "Как работает гарантия?"},
            ], ensure_ascii=False),
            "classification": None,
            "text_analysis": None,
            "analysis": None,
        }
    )

    assert classified_questions == ["Где мой заказ?", "Как работает гарантия?"]
    assert chat_model.schema is FAQTextDraft
    assert chat_model.messages is not None
    text_input = json.loads(chat_model.messages[1].content)
    assert text_input[0]["category"] == "доставка и оплата"
    assert text_input[1]["category"] == "гарантия и обслуживание"
    assert result["analysis"].summary == "Частые вопросы о доставке"
    assert [cluster.category for cluster in result["analysis"].clusters] == [
        "доставка и оплата",
        "гарантия и обслуживание",
    ]
    assert all(cluster.normalized_question == "Как получить помощь с заказом?"
               for cluster in result["analysis"].clusters)
    assert all(cluster.answer == "Проверьте статус заказа в личном кабинете."
               for cluster in result["analysis"].clusters)


@pytest.mark.asyncio
async def test_faq_classification_aggregates_jev_groups_and_keeps_unassigned_questions(
    monkeypatch,
):
    class FakeAnalyzer:
        def __init__(self):
            self.request = None

        async def ainvoke(self, request, *, config):
            self.request = request
            return {"analysis": FAQAnalysisDraft(
                summary="Основной поток вопросов — оплата.",
                clusters=[FAQClusterDraft(
                    source_indexes=[1, 2, 2, 99],
                    normalized_question="Как оплатить заказ?",
                    category=FAQCategory.DELIVERY,
                    faq_score=75,
                    rationale="Оба вопроса о способах оплаты.",
                )],
            )}

    analyzer = FakeAnalyzer()
    monkeypatch.setattr(faq_analysis, "_analyzer", lambda: analyzer)
    questions = [
        FAQQuestionInput(
            text="Как оплатить картой? Напишите на client@example.ru",
            frequency=4,
            answer_context=["Оплата картой доступна после подтверждения заказа."],
        ),
        FAQQuestionInput(text="Принимаете банковскую карту?", frequency=3),
        FAQQuestionInput(text="Какая гарантия на товар?", frequency=2),
    ]

    response = await faq_analysis.analyze_faq_questions(questions)

    assert analyzer.request is not None
    sent_questions = json.loads(analyzer.request["input_text"])
    assert "client@example.ru" not in analyzer.request["input_text"]
    assert sent_questions[0]["question"].endswith("[СКРЫТО]")
    assert sent_questions[0]["answer_context"] == ["Оплата картой доступна после подтверждения заказа."]
    assert response.question_count == 3
    assert response.summary == "Основной поток вопросов — оплата."
    assert response.clusters[0].source_indexes == [1, 2]
    assert response.clusters[0].category == "доставка и оплата"
    assert response.clusters[0].frequency == 7
    assert response.clusters[0].priority == "высокий"
    assert response.clusters[1].source_indexes == [3]
    assert response.clusters[1].category == "прочее"
    assert response.clusters[1].priority == "проверить"


@pytest.mark.asyncio
async def test_faq_analysis_falls_back_to_grounded_context_on_model_refusal(
    monkeypatch,
):
    class FakeAnalyzer:
        async def ainvoke(self, request, *, config):
            return {"analysis": FAQAnalysisDraft(
                summary="Проверка ответа",
                clusters=[FAQClusterDraft(
                    source_indexes=[1],
                    normalized_question="Как подключить устройство?",
                    category=FAQCategory.INSTALLATION,
                    faq_score=90,
                    rationale="Модель не смогла сформулировать ответ.",
                    answer="Недостаточно информации для ответа.",
                )],
            )}

    monkeypatch.setattr(faq_analysis, "_analyzer", lambda: FakeAnalyzer())
    response = await faq_analysis.analyze_faq_questions([
        FAQQuestionInput(
            text="Как подключить устройство?",
            answer_context=["Откройте настройки и выберите режим подключения."],
        ),
    ])

    assert response.clusters[0].answer == "Откройте настройки и выберите режим подключения."
    assert response.clusters[0].priority == "высокий"


@pytest.mark.asyncio
async def test_faq_analysis_marks_empty_unanswered_cluster_for_review(monkeypatch):
    class FakeAnalyzer:
        async def ainvoke(self, request, *, config):
            return {"analysis": FAQAnalysisDraft(
                summary="Проверка ответа",
                clusters=[FAQClusterDraft(
                    source_indexes=[1],
                    normalized_question="Что-то неизвестное?",
                    category=FAQCategory.OTHER,
                    faq_score=90,
                    rationale="Недостаточно данных.",
                )],
            )}

    monkeypatch.setattr(faq_analysis, "_analyzer", lambda: FakeAnalyzer())
    response = await faq_analysis.analyze_faq_questions([
        FAQQuestionInput(text="Что-то неизвестное?"),
    ])

    assert response.clusters[0].answer == ""
    assert response.clusters[0].priority == "проверить"
    assert "ручная проверка" in response.clusters[0].rationale


@pytest.mark.asyncio
async def test_faq_analysis_does_not_use_refusal_as_grounded_answer(monkeypatch):
    class FakeAnalyzer:
        async def ainvoke(self, request, *, config):
            return {"analysis": FAQAnalysisDraft(
                summary="Проверка отказа",
                clusters=[FAQClusterDraft(
                    source_indexes=[1],
                    normalized_question="Как настроить устройство?",
                    category=FAQCategory.INSTALLATION,
                    faq_score=90,
                    rationale="Есть вопрос.",
                    answer="Не могу ответить на этот вопрос.",
                )],
            )}

    monkeypatch.setattr(faq_analysis, "_analyzer", lambda: FakeAnalyzer())
    response = await faq_analysis.analyze_faq_questions([
        FAQQuestionInput(
            text="Как настроить устройство?",
            answer_context=["Не располагаю данными по этой модели."],
        )
    ])

    assert response.clusters[0].answer == ""
    assert response.clusters[0].priority == "проверить"


def test_faq_question_accepts_short_grounded_answer_context():
    question = FAQQuestionInput(text="Работает ли датчик?", answer_context=["Да"])

    assert question.answer_context == ["Да"]


@pytest.mark.asyncio
async def test_analyzer_keeps_question_reviewable_when_text_model_fails(monkeypatch):
    async def fake_classify_faq_questions(questions):
        return JEvClassificationDraft(assignments=[
            FAQCategoryAssignment(source_index=1, category=FAQCategory.INSTALLATION),
        ])

    class FailingModel:
        def with_structured_output(self, schema, *, method):
            return self

        async def ainvoke(self, messages, *, max_tokens):
            raise RuntimeError("provider refused structured output")

    monkeypatch.setattr(faq_analyzer, "classify_faq_questions", fake_classify_faq_questions)
    monkeypatch.setattr(faq_analyzer, "create_chat_model", lambda: FailingModel())

    result = await faq_analyzer.build_faq_analyzer().ainvoke(
        {
            "input_text": json.dumps([{
                "index": 1,
                "question": "Как подключить устройство?",
                "answer_context": ["Откройте настройки и выберите режим подключения."],
            }], ensure_ascii=False),
            "classification": None,
            "text_analysis": None,
            "analysis": None,
        }
    )

    cluster = result["analysis"].clusters[0]
    assert cluster.answer == "Откройте настройки и выберите режим подключения."
    assert cluster.faq_score == 0


async def test_faq_deadlines_keep_each_source_and_require_review(monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow_classification(questions: list[str]) -> JEvClassificationDraft:
        await asyncio.sleep(10)
        raise AssertionError("classification should have timed out")

    class SlowModel:
        def with_structured_output(self, schema: type[FAQTextDraft], *, method: str) -> "SlowModel":
            return self

        async def ainvoke(self, messages: list[HumanMessage], *, max_tokens: int) -> FAQTextDraft:
            await asyncio.sleep(10)
            raise AssertionError("generation should have timed out")

    monkeypatch.setattr(faq_analyzer.settings, "faq_classification_timeout_seconds", 0.03)
    monkeypatch.setattr(faq_analyzer.settings, "faq_generation_timeout_seconds", 0.03)
    monkeypatch.setattr(faq_analyzer, "classify_faq_questions", slow_classification)
    monkeypatch.setattr(faq_analyzer, "create_chat_model", SlowModel)
    monkeypatch.setattr(faq_analysis, "_analyzer", faq_analyzer.build_faq_analyzer)
    questions = [
        FAQQuestionInput(text="Поддерживает ли тестовая камера PoE?", answer_context=["Да, поддерживает."]),
        FAQQuestionInput(text="Вопрос об устройстве " + "а" * 800),
    ]
    response = await asyncio.wait_for(faq_analysis.analyze_faq_questions(questions), timeout=1)
    assert response.question_count == 2
    assert [cluster.source_indexes for cluster in response.clusters] == [[1], [2]]
    assert all(cluster.priority == "проверить" for cluster in response.clusters)
    assert response.clusters[0].answer == "Да, поддерживает."
    assert not response.clusters[1].answer
