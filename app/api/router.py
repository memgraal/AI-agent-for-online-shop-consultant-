from fastapi import APIRouter

from app.api.admin import assistant, catalog, faq, knowledge, prompts
from app.api.chat import routes as public_chat
from app.api.operator import routes as operator
from app.api.storefront import account, orders

router = APIRouter()
for feature_router in (
    public_chat.router,
    account.router,
    assistant.router,
    catalog.router,
    knowledge.router,
    prompts.router,
    faq.router,
    orders.router,
    operator.router,
):
    router.include_router(feature_router)
