"""Protected HTTP routes for FAQ analysis."""

import logging

from fastapi import APIRouter, Depends, HTTPException

from app.api.shared.documentation import endpoint_docs
from app.api.shared.contracts import ADMIN_FAQ_PREFIX
from app.api.shared.auth import require_admin
from app.schemas.content.faq import FAQAnalysisRequest, FAQAnalysisResponse
from app.services.knowledge.faq_analysis import analyze_faq_questions
from app.services.logging import log_event
from app.services.runtime.capacity.model_capacity import ModelOverloadedError

router = APIRouter(
    prefix=ADMIN_FAQ_PREFIX,
    tags=["FAQ analysis"],
    dependencies=[Depends(require_admin)],
)
logger = logging.getLogger("app.api.faq")


@router.post(
    "/analyze",
    response_model=FAQAnalysisResponse,
    **endpoint_docs(
        "Подготовить черновики FAQ",
        "Принимает до 100 входных вопросов с частотой, вариантами и контекстом. Возвращает группы со ссылками на входные позиции. Публикация выполняется отдельно в Workbench.",
        protected=True,
        errors={
            502: "Модель не вернула корректный результат.",
            503: "Провайдер не настроен или временно недоступен.",
        },
        examples={
            "questions": {
                "questions": [
                    {
                        "text": "Поддерживается ли PoE?",
                        "frequency": 4,
                        "answer_context": ["Да, эта модель поддерживает PoE."],
                    }
                ]
            }
        },
    ),
)
async def analyze_faq_endpoint(
    request: FAQAnalysisRequest,
) -> FAQAnalysisResponse:
    """Analyze supplied customer questions and return FAQ candidates."""
    try:
        return await analyze_faq_questions(request.questions)
    except ModelOverloadedError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI-сервис перегружен. Повторите запрос позже.",
            headers={"Retry-After": "5"},
        ) from exc
    except Exception as exc:
        log_event(
            logger,
            logging.ERROR,
            "faq.analysis_endpoint_failed",
            error_type=type(exc).__name__,
        )
        raise HTTPException(
            status_code=502,
            detail="Не удалось проанализировать вопросы для FAQ.",
        ) from exc
