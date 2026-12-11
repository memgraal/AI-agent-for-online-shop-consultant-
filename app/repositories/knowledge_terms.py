"""Stable token encoding shared by knowledge ingestion and search."""

from hashlib import sha256
import re


def search_terms(value: str) -> list[str]:
    # Bound GIN entry size even for a long unbroken string from an uploaded file.
    return sorted(
        {
            term if len(term) <= 200 else ":" + sha256(term.encode()).hexdigest()
            for term in re.findall(r"[\w-]+", value.casefold())
        }
    )


def chunk_keys(title: str, body: str) -> list[str]:
    return search_terms(body) + ["#" + term for term in search_terms(title)]


def explicit_product_code(query: str, product: str) -> str:
    if product and re.search(rf"(?<![\w+-]){re.escape(product)}(?![\w+-])", query.casefold()):
        return product
    return ""
