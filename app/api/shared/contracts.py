CHAT_PREFIX = "/api/chat"
OPERATOR_PREFIX = "/api/operator"
ADMIN_PREFIX = "/api/admin"
ADMIN_ASSISTANT_PREFIX = f"{ADMIN_PREFIX}/assistant"
ADMIN_FAQ_PREFIX = f"{ADMIN_PREFIX}/faq"
ADMIN_PROMPTS_PATH = f"{ADMIN_ASSISTANT_PREFIX}/prompts"
OPERATOR_QUEUE_PREFIX = f"{OPERATOR_PREFIX}/queue"
STOREFRONT_PREFIX = "/api/storefront"
STOREFRONT_CHAT_PREFIX = f"{STOREFRONT_PREFIX}/chat"

ADMIN_KEY_HEADER = "X-Admin-Key"
STOREFRONT_KEY_HEADER = "X-Storefront-Key"
OPERATOR_KEY_HEADER = "X-Operator-Key"
SHOP_ID_HEADER = "X-Shop-ID"
CUSTOMER_ID_HEADER = "X-Customer-ID"


def matches_prefix(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")
