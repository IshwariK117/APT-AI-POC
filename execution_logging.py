"""Request-scoped execution event store used by the API and integrations."""
from datetime import datetime, timezone
from uuid import uuid4
from contextvars import ContextVar

_contexts = {}
_current = ContextVar("execution_context", default=None)

def create_execution_context(request_id=None):
    request_id = request_id or str(uuid4())
    context = {"request_id": request_id, "status": "running", "events": []}
    _contexts[request_id] = context
    _current.set(request_id)
    return request_id

def log_event(event, metadata=None, request_id=None):
    request_id = request_id or _current.get()
    if not request_id:
        request_id = create_execution_context()
    item = {"event": event, "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat()}
    if metadata:
        item["metadata"] = {k: v for k, v in metadata.items()
                            if k in {"agent", "tool", "action", "duration_ms"}}
    _contexts[request_id]["events"].append(item)
    return item

def complete_execution(request_id=None, status="completed"):
    request_id = request_id or _current.get()
    if request_id in _contexts:
        _contexts[request_id]["status"] = status
    return get_execution_logs(request_id)

def get_execution_logs(request_id=None):
    request_id = request_id or _current.get()
    return _contexts.get(request_id, {"request_id": request_id, "status": "unknown", "events": []})

def reset_execution_context():
    _current.set(None)
