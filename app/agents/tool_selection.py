"""Lightweight, deterministic selection of customer tools for each model call."""

import re

from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool

from app.agents.state import AssistantState
from app.tools.customer import CUSTOMER_TOOLS, call_operator


_OPERATOR_REQUEST: re.Pattern[str] = re.compile(
    r"(?:(?:пожалуйста[ ,]+)?(?:позови(?:те)?|вызови(?:те)?|подключи(?:те)?) "
    r"(?:оператора|специалиста)|(?:свяжи(?:те)?|соедини(?:те)?) меня с оператором)[.! ]*",
    flags=re.IGNORECASE,
)


def select_customer_tools(state: AssistantState) -> list[BaseTool]:
    """Return only tools relevant to the latest turn; no extra model call is made."""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            if _OPERATOR_REQUEST.fullmatch(message.text.strip()):
                return list(CUSTOMER_TOOLS)
            break
    return [tool for tool in CUSTOMER_TOOLS if tool.name != call_operator.name]
