
import logging
import re
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api_key_manager import get_key, get_model
from api_key_routes import router as api_key_router
from agent_client import claude_usage_context, log_usage_summary, start_usage_tracking
from main import ask_claude
from request_router import route_request
from data_agent.data_main import ask_data_agent
from data_agent.write_operations.confirmation import (
    cancel_link_action,
    format_interpolation_preview,
    format_link_preview,
    get_pending_link_action,
)
from data_agent.write_operations.write_executor import (
    LinkPrevalidationError,
    execute_confirmed_link,
    execute_confirmed_interpolation,
    prepare_link_action,
    prepare_interpolation_action,
)
from data_agent.write_operations.write_client import LinkBackendError
from execution_logs import add_event, attach, new_execution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

_pending_data_request: dict[str, object] | None = None
_pending_link_request: dict[str, object] | None = None
_pending_candidate_selection: dict[str, object] | None = None
_recent_conversation: list[dict[str, str]] = []

_LINK_REQUEST = re.compile(
    r"\b(?:link|merge|join)\s+"
    r"(?:object|objects|trajectory|trajectories)\b",
    re.IGNORECASE,
)
_NEXT_LINK_REQUEST = re.compile(r"\bnext\s+link(?:ing)?\s+trajectory\b|\bnext\s+link\b", re.IGNORECASE)
_PROJECT_OBJECT_COUNT_REQUEST = re.compile(
    r"\b(?:how\s+many|count\s+the)\s+objects?\b.*\bproject\b",
    re.IGNORECASE,
)
_GAP_REQUEST = re.compile(r"\b(?:missing\s+frames?|gaps?)\b", re.IGNORECASE)
_NON_WRITE_LINK_QUERY = re.compile(
    r"\b(?:next\s+link(?:ing)?|which\s+object\s+should\s+i\s+link|"
    r"linking\s+suggestions?|suggest(?:ed)?\s+links?)\b"
    r"|^\s*(?:what|why|how|explain|describe)\b",
    re.IGNORECASE,
)
_CONFIRM_LINK = re.compile(r"^\s*confirm\s+link\s*$", re.IGNORECASE)
_CANCEL_LINK = re.compile(r"^\s*cancel\s+link\s*$", re.IGNORECASE)
_CONFIRM_INTERPOLATION = re.compile(r"^\s*confirm\s+interpolation\s*$", re.IGNORECASE)
_CANCEL_INTERPOLATION = re.compile(r"^\s*cancel\s+interpolation\s*$", re.IGNORECASE)


def _link_ids(message: str) -> list[int]:
    return [int(value) for value in re.findall(
        r"\bobject\s*(?:id)?\s*[:#=]?\s*(\d+)\b",
        message,
        re.IGNORECASE,
    )]


def _link_request_ids(message: str) -> tuple[int | None, int | None, int | None]:
    project_match = re.search(
        r"\bproject\s*(?:id)?\s*[:#=]?\s*(\d+)\b",
        message,
        re.IGNORECASE,
    )
    object_ids = _link_ids(message)
    if len(object_ids) < 2:
        return (
            int(project_match.group(1)) if project_match else None,
            object_ids[0] if object_ids else None,
            None,
        )

    # For “merge X into Y”, Y is the surviving target (object 1).
    merge_match = re.search(
        r"\bmerge\s+object\s*(?:id)?\s*[:#=]?\s*(\d+)\s+into\s+"
        r"object\s*(?:id)?\s*[:#=]?\s*(\d+)",
        message,
        re.IGNORECASE,
    )
    if merge_match:
        object_ids = [int(merge_match.group(2)), int(merge_match.group(1))]

    return (
        int(project_match.group(1)) if project_match else None,
        object_ids[0],
        object_ids[1],
    )


def _merge_link_request(message: str, default_project_id: int | None = None):
    global _pending_link_request
    project_id, object_1_id, object_2_id = _link_request_ids(message)
    if project_id is None:
        project_id = default_project_id
    pending = _pending_link_request
    if pending is not None:
        if project_id is None:
            project_id = pending.get("project_id")
        ids = [value for value in (object_1_id, object_2_id) if value is not None]
        if not ids and re.fullmatch(r"\s*\d+\s*", message):
            ids = [int(message)]
        existing = [pending.get("object_1_id"), pending.get("object_2_id")]
        for value in ids:
            if existing[0] is None:
                existing[0] = value
            elif existing[1] is None:
                existing[1] = value
        object_1_id, object_2_id = existing
    _pending_link_request = {
        "project_id": project_id,
        "object_1_id": object_1_id,
        "object_2_id": object_2_id,
    }
    return project_id, object_1_id, object_2_id

_SIMPLE_CHAT_RESPONSES = (
    (re.compile(
        r"^(?:hi|hello|hey|good morning|good afternoon|good evening)"
        r"[!,.?\s]*$",
        re.IGNORECASE,
    ), "Hi! How can I help you with APT today?"),
    (re.compile(
        r"^(?:thanks|thank you|thankyou|thx)[!,.?\s]*$",
        re.IGNORECASE,
    ), "You're welcome! How can I help with APT?"),
)


def _simple_chat_response(message: str) -> str | None:
    for pattern, response in _SIMPLE_CHAT_RESPONSES:
        if pattern.fullmatch(message.strip()):
            return response

    return None


# A short reply to a parameter question: "27", "project id 27", "object 0".
_PENDING_ANSWER = re.compile(
    r"\s*(?:(?:project|object)(?:\s*id)?\s*[:#=]?\s*)?\d+\s*",
    re.IGNORECASE,
)


def _data_value(message: str, label: str) -> int | None:
    match = re.search(
        rf"\b{label}\s*(?:id)?\s*[:#=]?\s*(\d+)\b",
        message,
        re.IGNORECASE,
    )
    return int(match.group(1)) if match else None


def _requires_object_id(message: str, object_id: int | None) -> bool:
    """Identify DATA requests that target one object or trajectory.

    Missing-frame requests are not listed: with only a Project ID they
    cover every object in the project.
    """

    if object_id is not None:
        return True

    return bool(re.search(
        r"\b(?:trajectory\s+(?:details?|length)|"
        r"start\s+frame|end\s+frame|object\s+details?)\b",
        message,
        re.IGNORECASE,
    ))


def _merge_data_request(
    message: str,
    start_new: bool = False,
    default_project_id: int | None = None,
) -> tuple[str, str | None]:
    """Merge explicit IDs into the small pending DATA context.

    Returns (request, missing) where missing is "project", "object",
    or None when the request is complete.
    """

    global _pending_data_request

    object_id = _data_value(message, "object")
    explicit_project_id = _data_value(message, "project")
    # An explicit ID in the message always wins over frontend context.
    project_id = (
        explicit_project_id
        if explicit_project_id is not None
        else default_project_id
    )

    # Some APT requests refer to the object using a standalone "ID N".
    # Exclude the ID that belongs to an explicit project expression.
    if object_id is None:
        standalone_id = re.search(
            r"(?<!project )(?<!object )\bID\s*[:#=]?\s*(\d+)\b",
            message,
            re.IGNORECASE,
        )
        if standalone_id:
            object_id = int(standalone_id.group(1))

    # A bare number answers whichever parameter is currently missing.
    if (
        not start_new
        and _pending_data_request is not None
        and re.fullmatch(r"\s*\d+\s*", message)
    ):
        number = int(message)
        if _pending_data_request.get("project_id") is None:
            project_id = number
        elif _pending_data_request.get("object_id") is None:
            object_id = number

    if start_new:
        # A new object request replaces old IDs instead of inheriting them.
        _pending_data_request = {
            "message": message,
            "object_id": object_id,
            "project_id": project_id,
        }
    elif _pending_data_request is not None:
        _pending_data_request["project_id"] = (
            project_id
            if project_id is not None
            else _pending_data_request.get("project_id")
        )
        _pending_data_request["object_id"] = (
            object_id
            if object_id is not None
            else _pending_data_request.get("object_id")
        )

    context = _pending_data_request
    if context is None:
        return message, None

    logger.info("Pending DATA request after merge: %s", context)

    original_message = str(context["message"])
    missing_project = context.get("project_id") is None
    missing_object = context.get("object_id") is None
    requires_object_id = _requires_object_id(
        str(context["message"]),
        context.get("object_id"),
    )

    if missing_project:
        return message, "project"

    if requires_object_id and missing_object:
        return message, "object"

    if not requires_object_id:
        _pending_data_request = None
        if _data_value(original_message, "project") is None:
            return (
                f"{original_message} in project ID {context['project_id']}",
                None,
            )
        return original_message, None

    original_project_id = _data_value(original_message, "project")
    original_object_id = _data_value(original_message, "object")

    if original_object_id is None:
        standalone_id = re.search(
            r"(?<!project )(?<!object )\bID\s*[:#=]?\s*(\d+)\b",
            original_message,
            re.IGNORECASE,
        )
        if standalone_id:
            original_object_id = int(standalone_id.group(1))

    suffix = ""
    if original_project_id is None:
        suffix = f" in project ID {context['project_id']}"
    if original_object_id is None:
        suffix += f" for object ID {context['object_id']}"

    merged = original_message
    merged += suffix

    _pending_data_request = None
    return merged, None


app = FastAPI(title="APT AI Agent API")
app.include_router(api_key_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AgentRequest(BaseModel):
    message: str
    project_id: int | None = None


class LinkActionRequest(BaseModel):
    action_id: str


class CandidateSelectionRequest(BaseModel):
    selection_id: str
    candidate_id: int


@app.get("/health")
def health_check():
    """Return service liveness and configuration status without exposing secrets."""
    return {
        "status": "ok",
        "model": get_model(),
        "key_configured": bool(get_key()),
    }


def _interpolation_success_text(action, remaining):
    response = f"Filled missing trajectory gaps for Project {action['project_id']}."
    if remaining is None:
        return response + " The result could not be verified."
    if remaining == 0:
        return response + " Verified: no missing trajectory gaps remain."
    return response + f" Verification found {remaining} gap(s) still remaining."


def _run_interpolation_confirmation(action_id: str | None = None) -> tuple[bool, str]:
    """Execute a pending interpolation action and ensure single-use cleanup."""
    try:
        _, action, remaining = execute_confirmed_interpolation(action_id)
        return True, _interpolation_success_text(action, remaining)
    except Exception as error:
        logger.exception("Confirmed interpolation failed")
        return False, f"The trajectory gaps could not be filled: {error}"
    finally:
        cancel_link_action(action_id)


def _run_link_confirmation(action_id: str | None = None) -> tuple[bool, str]:
    """Execute a pending link action and ensure single-use cleanup."""
    try:
        _, verified, action = execute_confirmed_link(action_id)
        return True, _link_success_text(verified, action)
    except LinkBackendError as error:
        logger.info("Link rejected by backend | error=%s", error)
        return False, f"The link was not performed: {error}"
    except Exception:
        logger.exception("Confirmed link execution failed")
        return False, "The link could not be completed. No success was reported."
    finally:
        cancel_link_action(action_id)


@app.post("/agent/interpolation/confirm")
def confirm_interpolation(request: LinkActionRequest):
    request_id, execution_log = new_execution()
    add_event(execution_log, "Confirmation action", "running", action="confirm")
    if get_pending_link_action(request.action_id) is None:
        add_event(execution_log, "Confirmation action", "failed", action="confirm")
        return attach(
            {"success": False, "action_type": "write_error", "response": "This interpolation confirmation is expired or unavailable."},
            request_id,
            execution_log,
        )
    succeeded, response = _run_interpolation_confirmation(request.action_id)
    add_event(execution_log, "Confirmation action", "completed" if succeeded else "failed", action="confirm")
    return attach(
        {
            "success": succeeded,
            "action_type": "write_result" if succeeded else "write_error",
            "response": response,
        },
        request_id,
        execution_log,
    )


def _confirmation_payload(action):
    payload = {
        "action_id": action["action_id"],
        "project_id": action["project_id"],
    }
    for key in (
            "object_1_id", "object_1_start",
            "object_1_end", "object_2_id", "object_2_start", "object_2_end",
            "action_kind", "object_id", "gap_count",
        ):
        if key in action:
            payload[key] = action[key]
    return payload


def _link_success_text(verified, action):
    text = (
        f"Objects linked successfully. Object ID {action['object_2_id']} "
        f"was linked into surviving Object ID {action['object_1_id']} "
        f"in Project {action['project_id']}."
    )
    return text + (
        " Updated object information was verified successfully."
        if verified else
        " The link succeeded, but updated information could not be verified."
    )


@app.post("/agent/link/confirm")
def confirm_link(request: LinkActionRequest):
    pending = get_pending_link_action(request.action_id)
    if pending is not None and pending.get("action_kind") == "interpolation":
        return confirm_interpolation(request)
    request_id, execution_log = new_execution()
    if pending is None:
        add_event(execution_log, "Confirmation action", "failed", action="confirm")
        return attach(
            {"success": False, "action_type": "link_error", "response": "This link confirmation is expired or no longer available."},
            request_id,
            execution_log,
        )
    succeeded, response = _run_link_confirmation(request.action_id)
    add_event(execution_log, "Confirmation action", "completed" if succeeded else "failed", action="confirm")
    return attach(
        {
            "success": succeeded,
            "action_type": "link_result" if succeeded else "link_error",
            "response": response,
        },
        request_id,
        execution_log,
    )


@app.post("/agent/link/cancel")
def cancel_link(request: LinkActionRequest):
    request_id, execution_log = new_execution()
    pending = get_pending_link_action(request.action_id)
    kind = "interpolation" if pending and pending.get("action_kind") == "interpolation" else "link"
    if not cancel_link_action(request.action_id):
        add_event(execution_log, "Confirmation action", "failed", action="cancel")
        return attach({"success": False, "action_type": "link_error", "response": "This link confirmation is expired or no longer available."}, request_id, execution_log)
    add_event(execution_log, "Confirmation action", "completed", action="cancel")
    return attach({"success": True, "action_type": "link_cancelled", "response": f"The pending {kind} operation was cancelled."}, request_id, execution_log)


@app.post("/agent/link/select")
def select_link_candidate(request: CandidateSelectionRequest):
    global _pending_candidate_selection
    selection = _pending_candidate_selection
    if selection is None or selection["selection_id"] != request.selection_id:
        return {"success": False, "action_type": "link_error", "response": "This candidate selection is no longer available."}

    candidates = selection["candidates"]
    candidate = next(
        (item for item in candidates if item.get("object_id") == request.candidate_id),
        None,
    )
    if candidate is None:
        return {"success": False, "action_type": "link_error", "response": "That candidate is not available for this request."}

    try:
        action = prepare_link_action(
            selection["project_id"],
            selection["source_object_id"],
            request.candidate_id,
        )
    except LinkPrevalidationError as error:
        return {"success": False, "action_type": "link_error", "response": f"The selected link is not allowed: {error}"}
    except ValueError as error:
        return {"success": False, "action_type": "link_error", "response": f"The selected link cannot be prepared: {error}"}

    _pending_candidate_selection = None
    response = (
        f"Do you want to link Object {request.candidate_id} into "
        f"Object {selection['source_object_id']}?\n\n"
        f"- Project ID: {selection['project_id']}\n"
        f"- Existing object end frame: {selection['source_end_frame']}\n"
        f"- Suggested object start frame: {candidate.get('start_frame')}\n"
        f"- Coordinate distance: {candidate.get('coordinate_distance', candidate.get('distance'))}"
    )
    return {
        "success": True,
        "action_type": "confirmation_required",
        "response": response,
        "action": _confirmation_payload(action),
    }


@app.post("/agent/request")
def agent_request(request: AgentRequest):
    global _pending_data_request, _pending_link_request, _pending_candidate_selection, _recent_conversation

    start_usage_tracking()

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty.",
        )

    request_id, execution_log = new_execution()
    add_event(execution_log, "Request received", "running")
    try:
        logger.info("Received frontend agent request")
        logger.info("Incoming project context | project_id=%s", request.project_id)
        link_confirmation_action = None
        candidate_selection = None

        pending_link = get_pending_link_action()
        is_next_link_request = bool(_NEXT_LINK_REQUEST.search(request.message))
        if (
            pending_link is not None
            and not _CONFIRM_LINK.fullmatch(request.message)
            and not _CANCEL_LINK.fullmatch(request.message)
            and _LINK_REQUEST.search(request.message)
            and not is_next_link_request
        ):
            # A new link request supersedes any stale pending confirmation.
            logger.info("New link request supersedes pending action")
            cancel_link_action()
            pending_link = None

        if pending_link is not None:
            confirmation_action = None
            pending_kind = pending_link.get("action_kind", "link")
            action_succeeded = True
            is_confirm = (
                (_CONFIRM_INTERPOLATION.fullmatch(request.message) is not None)
                if pending_kind == "interpolation"
                else (_CONFIRM_LINK.fullmatch(request.message) is not None)
            )
            is_cancel = (
                _CANCEL_LINK.fullmatch(request.message) is not None
                or _CANCEL_INTERPOLATION.fullmatch(request.message) is not None
            )

            if is_confirm and pending_kind == "interpolation":
                logger.info(
                    "Interpolation confirmation received | action_id=%s | project_id=%s",
                    pending_link["action_id"], pending_link["project_id"],
                )
                action_succeeded, response = _run_interpolation_confirmation()
                agent_type = "DATA"
            elif is_confirm:
                logger.info(
                    "Link confirmation received | action_id=%s | project_id=%s | "
                    "object_1_id=%s | object_2_id=%s",
                    pending_link["action_id"], pending_link["project_id"],
                    pending_link.get("object_1_id"), pending_link.get("object_2_id"),
                )
                action_succeeded, response = _run_link_confirmation()
                agent_type = "DATA"
            elif is_cancel:
                logger.info(
                    "Pending %s cancellation received | action_id=%s | project_id=%s",
                    pending_kind, pending_link["action_id"], pending_link["project_id"],
                )
                cancel_link_action()
                response = f"The pending {pending_kind} operation was cancelled."
                agent_type = "DATA"
                add_event(execution_log, "Confirmation action", "completed", agent=agent_type, action="cancel")
            else:
                logger.info(
                    "Confirmation still pending | kind=%s | action_id=%s | project_id=%s",
                    pending_kind, pending_link["action_id"], pending_link["project_id"],
                )
                response = (
                    format_interpolation_preview(pending_link)
                    if pending_kind == "interpolation"
                    else format_link_preview(pending_link)
                )
                confirmation_action = pending_link
                agent_type = "DATA"

            _recent_conversation.extend([
                {"role": "user", "content": request.message[:2000]},
                {"role": "assistant", "content": str(response)[:2000]},
            ])
            _recent_conversation = _recent_conversation[-6:]
            logger.info("Final agent response returned | agent=%s", agent_type)
            result_payload = {
                "success": action_succeeded,
                "agent": agent_type,
                "response": response,
            }
            add_event(execution_log, "Request completed", "completed", agent=agent_type)
            attach(result_payload, request_id, execution_log)
            if confirmation_action is not None:
                result_payload["action_type"] = "confirmation_required"
                result_payload["action"] = _confirmation_payload(confirmation_action)
            elif is_cancel:
                result_payload["action_type"] = "link_cancelled"
            else:
                result_payload["action_type"] = (
                    ("write_result" if action_succeeded else "write_error")
                    if pending_kind == "interpolation"
                    else ("link_result" if action_succeeded else "link_error")
                )
            return result_payload

        # Gap, next-link suggestion, and conceptual questions can mention "link"
        # without requesting a write merge. Keep those on the router / DATA path.
        is_gap_request = bool(_GAP_REQUEST.search(request.message))
        is_non_write_link_query = bool(_NON_WRITE_LINK_QUERY.search(request.message)) and len(_link_ids(request.message)) < 2
        is_new_link_request = (
            bool(_LINK_REQUEST.search(request.message))
            and not is_gap_request
            and not is_non_write_link_query
        )
        is_pending_link_followup = (
            _pending_link_request is not None
            and (
                _PENDING_ANSWER.fullmatch(request.message) is not None
                or bool(_link_ids(request.message))
                or _data_value(request.message, "project") is not None
            )
        )
        if not is_new_link_request and not is_pending_link_followup:
            _pending_link_request = None

        if is_new_link_request or is_pending_link_followup:
            logger.info("Request identified as LINK operation")
            if is_new_link_request:
                # A complete new link request must never inherit IDs from a
                # previously rejected or incomplete link request.
                _pending_link_request = None
            project_id, object_1_id, object_2_id = _merge_link_request(
                request.message,
                default_project_id=request.project_id,
            )
            logger.info(
                "Link request identifiers extracted | project_id=%s | object_1_id=%s | object_2_id=%s",
                project_id, object_1_id, object_2_id,
            )
            missing = []
            action = None
            if project_id is None:
                missing.append("Project ID")
            if object_1_id is None or object_2_id is None:
                missing.append("both Object IDs")
            if missing:
                response = "Please provide " + " and ".join(missing) + " to prepare the link."
                agent_type = "DATA"
            else:
                try:
                    action = prepare_link_action(project_id, object_1_id, object_2_id)
                except LinkPrevalidationError as error:
                    _pending_link_request = None
                    logger.info(
                        "Link rejected before confirmation | project_id=%s | "
                        "object_1_id=%s | object_2_id=%s | reason=%s",
                        error.project_id, error.object_1[0], error.object_2[0], error,
                    )
                    response = (
                        "Link operation not allowed.\n\n"
                        f"- Object {error.object_1[0]}: frames "
                        f"{error.object_1[1]}–{error.object_1[2]}\n"
                        f"- Object {error.object_2[0]}: frames "
                        f"{error.object_2[1]}–{error.object_2[2]}\n\n"
                        f"Reason: {error}\n\n"
                        "No changes have been made to the project."
                    )
                    agent_type = "DATA"
                except ValueError as error:
                    _pending_link_request = None
                    logger.info("Link rejected before confirmation | error=%s", error)
                    response = f"The link cannot be prepared: {error}"
                    agent_type = "DATA"
                    action = None
                else:
                    _pending_link_request = None
                    response = format_link_preview(action)
                    logger.info(
                        "Link confirmation preview shown | action_id=%s | project_id=%s | "
                        "object_1_id=%s | object_2_id=%s",
                        action["action_id"], project_id, object_1_id, object_2_id,
                    )
                    agent_type = "DATA"
                if action is not None:
                    link_confirmation_action = action

            _recent_conversation.extend([
                {"role": "user", "content": request.message[:2000]},
                {"role": "assistant", "content": str(response)[:2000]},
            ])
            _recent_conversation = _recent_conversation[-6:]
            logger.info("Final agent response returned | agent=%s", agent_type)
            result_payload = {
                "success": True,
                "agent": agent_type,
                "response": response,
            }
            add_event(execution_log, "Request completed", "completed", agent=agent_type)
            attach(result_payload, request_id, execution_log)
            if link_confirmation_action is not None:
                result_payload["action_type"] = "confirmation_required"
                result_payload["action"] = _confirmation_payload(link_confirmation_action)
            return result_payload

        # A numeric answer to a pending parameter question is deterministic.
        pending_answer = (
            _pending_data_request is not None
            and _PENDING_ANSWER.fullmatch(request.message) is not None
        )

        fast_chat_response = _simple_chat_response(request.message)

        # Step 1: Handle obvious casual messages locally; route everything
        # else through Claude's existing classification flow.
        if _PROJECT_OBJECT_COUNT_REQUEST.search(request.message):
            agent_type, chat_response = "DATA", ""
            logger.info("Project object-count DATA fast path selected")
        elif fast_chat_response is not None:
            agent_type, chat_response = "CHAT", fast_chat_response
            logger.info("Simple chat fast path selected")
        elif pending_answer:
            agent_type, chat_response = "DATA", ""
        else:
            pending_text = (
                str(_pending_data_request.get("message"))
                if _pending_data_request is not None
                else None
            )
            agent_type, chat_response = route_request(
                request.message,
                pending_context=pending_text,
                conversation_history=_recent_conversation,
                project_id=request.project_id,
            )

        logger.info("Selected agent: %s", agent_type)
        add_event(execution_log, "Agent selected", "completed", agent=agent_type)
        logger.info("Pending DATA request: %s", _pending_data_request)

        # Step 2: Route to the appropriate agent.
        preview_url = None
        preview_title = None
        if agent_type == "CHAT":
            add_event(execution_log, "Preparing response", "running", agent="CHAT")
            response = chat_response or "How can I help you?"
            add_event(execution_log, "Chat response ready", "completed", agent="CHAT")

        elif agent_type == "CODE":
            add_event(execution_log, "Generating code", "running", agent="CODE")
            _pending_data_request = None
            code_result = ask_claude(request.message, return_metadata=True)
            response = code_result["text"]
            preview_url = code_result.get("preview_url")
            preview_title = code_result.get("preview_title")
            add_event(execution_log, "Code generation", "completed", agent="CODE")

        elif agent_type == "DATA":
            add_event(execution_log, "Retrieving project data", "running", agent="DATA")
            data_request, missing_parameter = _merge_data_request(
                request.message,
                start_new=not pending_answer,
                default_project_id=request.project_id,
            )
            logger.info(
                "Merged DATA request | data_request=%s | resolved_project_id=%s | missing_parameter=%s",
                data_request,
                _data_value(data_request, "project")
                if _data_value(data_request, "project") is not None
                else (
                    _pending_data_request.get("project_id")
                    if _pending_data_request is not None
                    else request.project_id
                ),
                missing_parameter,
            )

            if missing_parameter:
                response = (
                    "Which Project ID should I check?"
                    if missing_parameter == "project"
                    else "Which Object ID should I check?"
                )
                add_event(execution_log, "Required information", "completed", agent="DATA")
            else:
                logger.info("Calling ask_data_agent()")
                add_event(execution_log, "Data tool execution", "running", agent="DATA", tool="data_agent")
                wants_next_link = _NEXT_LINK_REQUEST.search(data_request) is not None
                wants_gap_action = _GAP_REQUEST.search(data_request) is not None
                data_result = ask_data_agent(
                    data_request,
                    return_metadata=wants_next_link or wants_gap_action,
                )
                if wants_next_link and isinstance(data_result, dict):
                    response = data_result["text"]
                    project_id = _data_value(data_request, "project")
                    candidates = [
                        candidate
                        for result in data_result["next_link_results"]
                        for candidate in result.get("candidates", [])
                    ]
                    if len(candidates) == 1:
                        result = data_result["next_link_results"][0]
                        source_id = result.get("source_object_id")
                        candidate_id = candidates[0].get("object_id")
                        if project_id is not None and source_id is not None and candidate_id is not None:
                            try:
                                link_confirmation_action = prepare_link_action(
                                    project_id, source_id, candidate_id
                                )
                            except (ValueError, LinkPrevalidationError) as error:
                                logger.info(
                                    "Next-link candidate not linkable | project_id=%s | "
                                    "source_object_id=%s | candidate_object_id=%s | reason=%s",
                                    project_id, source_id, candidate_id, error,
                                )
                            else:
                                response += (
                                    f"\n\nDo you want to link Object {candidate_id} "
                                    f"into Object {source_id}?\n\n"
                                    f"- Project ID: {project_id}\n"
                                    f"- Existing object end frame: {result.get('source_end_frame')}\n"
                                    f"- Suggested object start frame: {candidates[0].get('start_frame')}\n"
                                    f"- Coordinate distance: {candidates[0].get('coordinate_distance', candidates[0].get('distance'))}"
                                )
                    elif len(candidates) > 1:
                        result = data_result["next_link_results"][0]
                        selection_id = str(uuid4())
                        _pending_candidate_selection = {
                            "selection_id": selection_id,
                            "project_id": project_id,
                            "source_object_id": result.get("source_object_id"),
                            "source_end_frame": result.get("source_end_frame"),
                            "candidates": candidates,
                        }
                        candidate_selection = {
                            "selection_id": selection_id,
                            "project_id": project_id,
                            "source_object_id": result.get("source_object_id"),
                            "source_end_frame": result.get("source_end_frame"),
                            "candidates": candidates,
                        }
                        logger.info(
                            "Multiple next-link candidates found; selection required | "
                            "selection_id=%s | count=%s",
                            selection_id, len(candidates),
                        )
                elif wants_gap_action and isinstance(data_result, dict):
                    response = data_result["text"]
                    gap_count = 0
                    object_id = None
                    for gap_result in data_result["gap_results"]:
                        data = gap_result["data"]
                        if gap_result["tool"] == "find_trajectory_gaps":
                            object_id = data.get("object_id")
                            gap_count += len(data.get("gaps", []))
                        else:
                            gap_count += sum(
                                len(item.get("gaps", []))
                                for item in data.get("objects", [])
                            )
                    if gap_count:
                        project_id = _data_value(data_request, "project")
                        if project_id is None:
                            project_id = (
                                data_result["gap_results"][0]["data"].get("project_id")
                                or (_pending_data_request or {}).get("project_id")
                                or request.project_id
                            )
                        if project_id is not None:
                            link_confirmation_action = prepare_interpolation_action(
                                project_id, object_id, gap_count
                            )
                            response += "\n\n" + format_interpolation_preview(link_confirmation_action)
                else:
                    response = data_result
                add_event(execution_log, "Data tool execution", "completed", agent="DATA", tool="data_agent")

        elif agent_type == "BOTH":

            response = (
                "This request requires both Code Agent and Data Agent. "
                "Combined requests are not supported yet. "
                "Please separate your request into two tasks."
            )

        else:

            response = "Could you clarify the APT task you want to perform?"

        _recent_conversation.extend([
            {"role": "user", "content": request.message[:2000]},
            {"role": "assistant", "content": str(response)[:2000]},
        ])
        _recent_conversation = _recent_conversation[-6:]

        logger.info("Final agent response returned | agent=%s", agent_type)

        result_payload = {
            "success": True,
            "agent": agent_type,
            "response": response,
        }
        add_event(execution_log, "Request completed", "completed", agent=agent_type)
        attach(result_payload, request_id, execution_log)
        if agent_type == "CODE" and preview_url:
            result_payload["preview_url"] = preview_url
            result_payload["preview_title"] = preview_title
        if link_confirmation_action is not None:
            result_payload["action_type"] = "confirmation_required"
            result_payload["action"] = _confirmation_payload(link_confirmation_action)
            logger.info(
                "Structured write confirmation response | action_type=%s | "
                "action_id=%s | project_id=%s",
                result_payload["action_type"],
                link_confirmation_action["action_id"],
                link_confirmation_action["project_id"],
            )
        elif candidate_selection is not None:
            result_payload["action_type"] = "candidate_selection_required"
            result_payload["candidate_selection"] = candidate_selection
        return result_payload

    except Exception:
        logger.exception("Agent request failed")
        add_event(execution_log, "Request failed", "failed")

        raise HTTPException(
            status_code=500,
            detail="The AI agent could not complete the request.",
        )
    finally:
        log_usage_summary()
        claude_usage_context.set(None)
