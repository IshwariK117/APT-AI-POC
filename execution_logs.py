"""Small, request-scoped execution log helpers.

Logs intentionally contain only lifecycle metadata and safe identifiers. They
must never contain prompts, provider responses, credentials, or reasoning.
"""

from datetime import datetime, timezone
from uuid import uuid4
from execution_logging import create_execution_context, log_event, complete_execution


def new_execution(request_id: str | None = None) -> tuple[str, list[dict[str, object]]]:
    request_id = create_execution_context(request_id)
    return request_id, []


def add_event(events: list[dict[str, object]], step: str, status: str, **details: object) -> None:
    safe_details = {
        key: value for key, value in details.items()
        if key in {"agent", "tool", "action", "duration_ms"}
        and isinstance(value, (str, int, float, bool))
    }
    event = {
        "step": step,
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **safe_details,
    }
    events.append(event)
    log_event(step.upper().replace(" ", "_"), details)


def attach(payload: dict[str, object], request_id: str, events: list[dict[str, object]]) -> dict[str, object]:
    complete_execution(request_id)
    payload["request_id"] = request_id
    payload["execution_log"] = events
    return payload
