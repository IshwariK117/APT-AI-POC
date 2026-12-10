from datetime import datetime, timedelta, timezone
from threading import Lock
from uuid import uuid4
import logging


logger = logging.getLogger(__name__)


CONFIRMATION_TTL = timedelta(minutes=5)
_lock = Lock()
_pending_action = None


def create_link_action(payload):
    global _pending_action
    now = datetime.now(timezone.utc)
    action = {
        "action_id": str(uuid4()),
        **payload,
        "created_at": now,
        "expires_at": now + CONFIRMATION_TTL,
        "status": "awaiting_confirmation",
    }
    with _lock:
        _pending_action = action
    if action.get("action_kind") == "interpolation":
        logger.info(
            "Interpolation confirmation preview created | action_id=%s | project_id=%s",
            action["action_id"], action["project_id"],
        )
    else:
        logger.info(
            "Link confirmation preview created | action_id=%s | project_id=%s | "
            "object_1_id=%s | object_2_id=%s",
            action["action_id"], action["project_id"],
            action["object_1_id"], action["object_2_id"],
        )
    return action


def create_interpolation_action(payload):
    return create_link_action({**payload, "action_kind": "interpolation"})


def format_interpolation_preview(action):
    scope = f"Object ID {action['object_id']}" if action.get("object_id") is not None else "all objects"
    return (
        f"I found {action['gap_count']} missing trajectory gap(s) for {scope} "
        f"in Project {action['project_id']}.\n\n"
        "Filling these gaps will modify project data and create an undoable "
        "backend operation.\n\nDo you want to fill the missing trajectory gaps?"
    )


def get_pending_link_action(action_id=None):
    with _lock:
        action = _pending_action
        if action is None:
            return None
        if action_id is not None and action["action_id"] != action_id:
            return None
        if action["expires_at"] <= datetime.now(timezone.utc):
            return None
        return dict(action)


def claim_link_action(action_id=None):
    """Atomically claim an unexpired action so it can execute only once."""
    global _pending_action
    with _lock:
        action = _pending_action
        if action is None or action["expires_at"] <= datetime.now(timezone.utc):
            _pending_action = None
            return None
        if action_id is not None and action["action_id"] != action_id:
            return None
        if action["status"] != "awaiting_confirmation":
            return None
        action = dict(action)
        action["status"] = "executing"
        _pending_action = action
        logger.info(
            "Pending action claimed | action_id=%s | project_id=%s | kind=%s",
            action["action_id"], action["project_id"],
            action.get("action_kind", "link"),
        )
        return action


def cancel_link_action(action_id=None):
    global _pending_action
    with _lock:
        if action_id is not None and (
            _pending_action is None or _pending_action["action_id"] != action_id
        ):
            return False
        _pending_action = None
    logger.info("Pending link operation cancelled")
    return True


def clear_link_action():
    cancel_link_action()


def format_link_preview(action):
    return (
        f"I am ready to link Object ID {action['object_2_id']} into "
        f"Object ID {action['object_1_id']} in Project {action['project_id']}.\n\n"
        f"- Object {action['object_1_id']}: frames "
        f"{action['object_1_start']}–{action['object_1_end']}\n"
        f"- Object {action['object_2_id']}: frames "
        f"{action['object_2_start']}–{action['object_2_end']}\n"
        f"- Object {action['object_1_id']} will remain as the surviving object.\n\n"
        "This operation will modify project data and can be undone using the "
        "backend undo functionality.\n\n"
        "Do you want to proceed with linking these objects?"
    )
