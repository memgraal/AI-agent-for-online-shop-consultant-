"""Common OpenAPI metadata for the public and authenticated API routes."""

from collections.abc import Mapping
from typing import Literal, TypedDict

from app.api.shared.contracts import SHOP_ID_HEADER


API_DESCRIPTION = """
ИИ-сервис магазина SSS. В многомагазинном режиме каждый магазин использует
свои данные, историю и настройки.

### Доступ

- Публичные HTTP-запросы к чату и WebSocket требуют разрешённый `Origin`.
- CMS передаёт серверный `X-Storefront-Key` вместе с `X-Customer-ID`.
- Админские операции используют `X-Admin-Key`, операторская очередь — `X-Operator-Key`.
- У защищённых запросов можно указать `X-Shop-ID`. Он должен совпадать с магазином ключа.
  В многомагазинном режиме публичная заявка оператору также требует `Origin`.

Ход чата ограничен семью секундами или меньшим значением настройки сервиса.
Если дедлайн истёк, обычный HTTP возвращает 504, открытый SSE или WebSocket
возвращает событие `error` с кодом `deadline_exceeded`.

Ключи CMS, администратора и оператора используются только на стороне сервера.
Для вызова публичного чата из Swagger добавьте адрес Swagger в разрешённые
источники магазина. В браузере заголовком Origin управляет сам браузер.
Явно указать Origin можно через HTTP-клиент, например `curl`.

### WebSocket чата

Откройте `ws://<host>/api/chat/ws` или `wss://<host>/api/chat/ws` с разрешённым Origin.
В одном соединении обрабатывается один диалог, запросы выполняются последовательно.

```json
{"request_id":"turn-1","message":"Сравни две модели камер","detail":"detailed","stream":true}
```

При `stream: false` сервер возвращает кадр `result` с готовым ответом и
`conversation_id`. При `stream: true` могут приходить кадры `progress`,
затем `token` с полным текстом и `done` с ID диалога. Сбой приходит кадром `error`
с `code` и `message`. В кадрах ответа возвращается `request_id`. Для продолжения
после переподключения передайте сохранённый `conversation_id`. Для нового
диалога откройте новое соединение.
"""

TAGS_METADATA: list[dict[str, str]] = [
    {
        "name": "customer chat",
        "description": "Публичный чат по разрешённому Origin. Обычный HTTP, SSE и WebSocket.",
    },
    {
        "name": "storefront account chat",
        "description": "Личный кабинет и расчёт корзины через сервер CMS.",
    },
    {
        "name": "checkout helpers",
        "description": "Проверка формата реквизитов и предварительный расчёт по переданным данным.",
    },
    {
        "name": "operator handoff",
        "description": "Публичная заявка и закрытая очередь операторов.",
    },
    {
        "name": "admin assistant",
        "description": "Чат администратора, настройки, аналитика и обращения.",
    },
    {
        "name": "admin catalog",
        "description": "Классификация, черновики SEO, нормализация и кандидаты в дубли.",
    },
    {
        "name": "admin knowledge",
        "description": "Загрузка источников, версии и жизненный цикл документов.",
    },
    {
        "name": "admin prompts",
        "description": "Профиль магазина и точечное обновление промптов по ролям.",
    },
    {
        "name": "FAQ analysis",
        "description": "Пакетный анализ групп вопросов для FAQ Workbench.",
    },
    {
        "name": "system",
        "description": "Проверки процесса, базы агента и наличия конфигурации.",
    },
]

_ERROR_SCHEMA: dict[str, object] = {
    "type": "object",
    "required": ["detail"],
    "properties": {"detail": {"type": "string"}},
}
_RETRY_AFTER: dict[str, object] = {
    "description": "Задержка до повтора в секундах, если сервер передал заголовок.",
    "schema": {"type": "integer"},
}


class EndpointDocs(TypedDict):
    summary: str
    description: str
    responses: dict[int | str, dict[str, object]]
    openapi_extra: dict[str, object]


def endpoint_docs(
    summary: str,
    description: str,
    *,
    errors: Mapping[int, str] | None = None,
    protected: bool = False,
    origin: Literal["required", "shop"] | None = None,
    examples: Mapping[str, object] | None = None,
    streaming: bool = False,
) -> EndpointDocs:
    descriptions: dict[int, str] = {
        403: "Origin не разрешён или магазин не определён.",
        429: "Превышен лимит запросов.",
        503: "Сервис временно недоступен.",
    }
    parameters: list[dict[str, object]] = []
    if protected:
        descriptions[401] = "Неверные или отсутствующие учётные данные."
        parameters.append(
            {
                "name": SHOP_ID_HEADER,
                "in": "header",
                "required": False,
                "description": "При наличии должен совпадать с магазином ключа в многомагазинном режиме.",
                "schema": {"type": "string"},
            }
        )
    if origin is not None:
        parameters.append(
            {
                "name": "Origin",
                "in": "header",
                "required": origin == "required",
                "description": "Разрешённый источник витрины."
                if origin == "required"
                else "Обязателен в многомагазинном режиме для определения магазина.",
                "schema": {"type": "string"},
            }
        )
    if errors:
        descriptions.update(errors)
    responses: dict[int | str, dict[str, object]] = {
        code: {
            "description": description,
            "content": {"application/json": {"schema": _ERROR_SCHEMA}},
        }
        for code, description in descriptions.items()
    }
    for code in (429, 503):
        responses[code]["headers"] = {"Retry-After": _RETRY_AFTER}
    if streaming:
        responses[200] = {
            "description": "Поток событий SSE. Последнее событие — done с ID диалога или error.",
            "content": {
                "text/event-stream": {
                    "schema": {"type": "string"},
                    "example": 'event: token\ndata: {"text":"Камера поддерживает PoE."}\n\n'
                    'event: done\ndata: {"conversation_id":"conversation-id"}\n\n',
                },
            },
        }
    extra: dict[str, object] = {}
    if parameters:
        extra["parameters"] = parameters
    if examples:
        extra["requestBody"] = {
            "content": {
                "application/json": {
                    "examples": {
                        name: {"value": value} for name, value in examples.items()
                    }
                }
            },
        }
    return {
        "summary": summary,
        "description": description,
        "responses": responses,
        "openapi_extra": extra,
    }
