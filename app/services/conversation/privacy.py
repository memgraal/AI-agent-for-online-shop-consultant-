import re

_BUSINESS_IDENTIFIER = re.compile(
    r"(?i)\b(инн|кпп|огрн(?:ип)?)\s*[:=]?\s*(?:[0-9][ \t-]*){8,14}[0-9](?![0-9])"
)
_KPP_IDENTIFIER = re.compile(
    r"(?i)\b(кпп)\s*[:=]?\s*(?:[0-9][ \t-]*){4}(?:[0-9a-z][ \t-]*){2}[0-9](?:[ \t-]*[0-9]){2}(?!\w)"
)
_PERSONAL_DATA_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-zА-Яа-я]{2,}\b"),
    re.compile(r"(?<!\w)(?:\+?\d[\s().-]*){10,15}(?!\w)"),
    re.compile(r"\b\d{10,12}\b"),
    re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
    re.compile(
        r"(?im)\b(?:адрес(?: доставки)?|фио|полное имя|меня зовут|паспорт|снилс|"
        r"номер карты|пароль|код подтверждения|api[- ]?ключ|bearer)"
        r"(?:[ \t]*[:=][ \t]*|[ \t]+)[^\n;!?]{2,160}"
    ),
)


def redact_personal_data(value: str) -> str:
    """Mask common email, phone and tax/long numeric identifiers before model calls."""
    value = _BUSINESS_IDENTIFIER.sub(r"\1 [СКРЫТО]", value)
    value = _KPP_IDENTIFIER.sub(r"\1 [СКРЫТО]", value)
    for pattern in _PERSONAL_DATA_PATTERNS:
        value = pattern.sub("[СКРЫТО]", value)
    return value
