from collections import Counter
from threading import Lock


_EVENT_METRICS = {
    "llm.request_completed": "sss_ai_model_requests_completed_total",
    "llm.request_failed": "sss_ai_model_requests_failed_total",
    "chat.deadline_exceeded": "sss_ai_chat_deadlines_total",
    "chat.retrieved_data_fallback": "sss_ai_chat_retrieved_data_fallbacks_total",
    "chat.catalog_cards_rendered": "sss_ai_chat_catalog_cards_rendered_total",
    "agent.unverified_source_link": "sss_ai_chat_unverified_source_links_total",
    "faq.classification_fallback": "sss_ai_faq_classification_fallbacks_total",
    "faq.text_generation_fallback": "sss_ai_faq_generation_fallbacks_total",
    "chat.completed": "sss_ai_chat_responses_total",
    "chat.stream_completed": "sss_ai_chat_streams_total",
    "shop.initialization_failed": "sss_ai_shop_initialization_failures_total",
    "shop.database_unavailable": "sss_ai_shop_database_failures_total",
    "conversation.retention_failed": "sss_ai_retention_failures_total",
}
_counts: Counter[str] = Counter()
_latency_buckets = (0.25, 0.5, 1, 2, 3, 5, 7, 10)
_latency_counts: Counter[float] = Counter()
_lock = Lock()


def observe(event: str, duration: object = None) -> None:
    metric = _EVENT_METRICS.get(event)
    if metric is None:
        return
    with _lock:
        _counts[metric] += 1
        if event in {"chat.completed", "chat.stream_completed"} and isinstance(
            duration, (float, int)
        ):
            _counts["sss_ai_chat_duration_milliseconds_total"] += round(duration)
            _counts["chat_duration_count"] += 1
            for bucket in _latency_buckets:
                _latency_counts[bucket] += duration <= bucket * 1000


def render(ready_shops: int, configured_shops: int) -> str:
    with _lock:
        lines = [f"{name} {_counts[name]}" for name in sorted(_EVENT_METRICS.values())]
        lines += ["# TYPE sss_ai_chat_duration_seconds histogram"]
        lines += [
            f'sss_ai_chat_duration_seconds_bucket{{le="{bucket}"}} {_latency_counts[bucket]}'
            for bucket in _latency_buckets
        ]
        lines += [
            f'sss_ai_chat_duration_seconds_bucket{{le="+Inf"}} {_counts["chat_duration_count"]}',
            f"sss_ai_chat_duration_seconds_count {_counts['chat_duration_count']}",
            f"sss_ai_chat_duration_seconds_sum {_counts['sss_ai_chat_duration_milliseconds_total'] / 1000}",
        ]
    return "\n".join(
        lines
        + [
            f"sss_ai_shops_ready {ready_shops}",
            f"sss_ai_shops_configured {configured_shops}",
            "",
        ]
    )
