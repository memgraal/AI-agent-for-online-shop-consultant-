from app.shop_context import for_shop
from app.agents.common import build_tool_agent, model_node
from app.agents.tool_selection import select_customer_tools
from app.providers.chat_model import create_chat_model
from app.services.runtime.configuration.content_controls import content_controls
from app.services.runtime.configuration.prompts import resolve_prompt
from app.tools.customer import CUSTOMER_TOOLS, call_operator


CATALOG_SKU_INSTRUCTION = """Обязательное правило для ответа по каталогу:
если ты использовал search_catalog и перечисляешь товары, указывай SKU каждой
позиции точно в том виде, в котором его вернул инструмент. Не сокращай и не
изменяй SKU. Для каждой позиции используй формат «Артикул (SKU): <значение>».
Указывай артикул на отдельной строке без дополнительного текста, кавычек и разметки.
"""


async def _customer_prompt() -> str:
    controls = for_shop(content_controls, lambda shop: shop.content_controls)
    return (
        f"{await resolve_prompt('customer')}\n\n"
        f"{CATALOG_SKU_INSTRUCTION}\n\n"
        "Выбирай инструменты по смыслу запроса и контексту диалога. "
        "Каталог используй для подбора, цены и наличия, а базу знаний — для инструкций, "
        "совместимости и правил магазина. Сравнивай товары по известным моделям или артикулам. "
        "Если нужны только названия товаров, артикулы и ссылки, передай output=cards в search_catalog. "
        "Если модели надо определить, сначала найди их в каталоге. "
        "На приветствие или общеизвестный вопрос без данных магазина ответь напрямую. "
        "Если для поиска или расчёта "
        "не хватает данных, задай уточняющий вопрос. Данные магазина проверяй через инструменты. "
        "Утверждай, что поиск ничего не нашёл, только когда инструмент действительно "
        "вернул пустой результат. Если инструмент обращения вернул accepted, оператор "
        "принял заявку. При queued_local передай сообщение об очереди из инструмента.\n\n"
        f"{controls.prompt_overlay()}"
    )


def build_customer_agent():
    llm = create_chat_model()
    return build_tool_agent(
        model_node(
            llm,
            tools=CUSTOMER_TOOLS,
            tool_selector=select_customer_tools,
            required_tool=call_operator.name,
            topic_guard=for_shop(content_controls, lambda shop: shop.content_controls).disabled_topic_response,
            prompt=_customer_prompt,
        ),
        CUSTOMER_TOOLS,
        tool_selector=select_customer_tools,
    )
