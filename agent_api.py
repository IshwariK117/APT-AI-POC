
import logging
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from main import ask_claude
from request_router import route_request
from data_agent.data_main import ask_data_agent
from data_agent.write_operations.confirmation import (
    cancel_link_action,
    format_link_preview,
    get_pending_link_action,
)
from data_agent.write_operations.write_executor import (
    LinkPrevalidationError,
    execute_confirmed_link,
    prepare_link_action,
)
from data_agent.write_operations.write_client import LinkBackendError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

_pending_data_request: dict[str, object] | None = None
_pending_link_request: dict[str, object] | None = None
_recent_conversation: list[dict[str, str]] = []

_LINK_REQUEST = re.compile(r"\b(?:link|merge|join)\b", re.IGNORECASE)
_CONFIRM_LINK = re.compile(r"^\s*confirm\s+link\s*$", re.IGNORECASE)
_CANCEL_LINK = re.compile(r"^\s*cancel\s+link\s*$", re.IGNORECASE)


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


def _merge_link_request(message: str):
    global _pending_link_request
    project_id, object_1_id, object_2_id = _link_request_ids(message)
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
) -> tuple[str, str | None]:
    """Merge explicit IDs into the small pending DATA context.

    Returns (request, missing) where missing is "project", "object",
    or None when the request is complete.
    """

    global _pending_data_request

    object_id = _data_value(message, "object")
    project_id = _data_value(message, "project")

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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AgentRequest(BaseModel):
    message: str


@app.post("/agent/request")
def agent_request(request: AgentRequest):
    global _pending_data_request, _pending_link_request, _recent_conversation

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty.",
        )

    try:
        logger.info("Received frontend agent request")

        pending_link = get_pending_link_action()
        if (
            pending_link is not None
            and not _CONFIRM_LINK.fullmatch(request.message)
            and not _CANCEL_LINK.fullmatch(request.message)
            and _LINK_REQUEST.search(request.message)
        ):
            # A new link request supersedes any stale pending confirmation.
            logger.info("New link request supersedes pending action")
            cancel_link_action()
            pending_link = None

        if pending_link is not None:
            if _CONFIRM_LINK.fullmatch(request.message):
                logger.info(
                    "Link confirmation received | action_id=%s | project_id=%s | "
                    "object_1_id=%s | object_2_id=%s",
                    pending_link["action_id"], pending_link["project_id"],
                    pending_link["object_1_id"], pending_link["object_2_id"],
                )
                try:
                    try:
                        result, verified, action = execute_confirmed_link()
                    finally:
                        # Never leave a consumed/failed action behind.
                        cancel_link_action()
                except LinkBackendError as error:
                    response = f"The link was not performed: {error}"
                    logger.info("Link rejected by backend | error=%s", error)
                except Exception:
                    logger.exception("Confirmed link execution failed")
                    response = "The link could not be completed. No success was reported."
                else:
                    response = (
                        f"Objects linked successfully. Object ID {action['object_2_id']} "
                        f"was linked into surviving Object ID {action['object_1_id']} "
                        f"in Project {action['project_id']}."
                    )
                    if verified:
                        response += " Updated object information was verified successfully."
                    else:
                        response += " The link succeeded, but updated information could not be verified."
                agent_type = "DATA"
            elif _CANCEL_LINK.fullmatch(request.message):
                logger.info(
                    "Link cancellation received | action_id=%s | project_id=%s",
                    pending_link["action_id"], pending_link["project_id"],
                )
                cancel_link_action()
                response = "The pending link operation was cancelled."
                agent_type = "DATA"
            else:
                logger.info(
                    "Link confirmation still pending | action_id=%s | project_id=%s",
                    pending_link["action_id"], pending_link["project_id"],
                )
                response = format_link_preview(pending_link)
                agent_type = "DATA"

            _recent_conversation.extend([
                {"role": "user", "content": request.message[:2000]},
                {"role": "assistant", "content": str(response)[:2000]},
            ])
            _recent_conversation = _recent_conversation[-6:]
            logger.info("Final agent response returned | agent=%s", agent_type)
            return {
                "success": True,
                "agent": agent_type,
                "response": response,
            }

        is_new_link_request = bool(_LINK_REQUEST.search(request.message))
        if is_new_link_request or _pending_link_request is not None:
            logger.info("Request identified as LINK operation")
            if is_new_link_request:
                # A complete new link request must never inherit IDs from a
                # previously rejected or incomplete link request.
                _pending_link_request = None
            project_id, object_1_id, object_2_id = _merge_link_request(request.message)
            logger.info(
                "Link request identifiers extracted | project_id=%s | object_1_id=%s | object_2_id=%s",
                project_id, object_1_id, object_2_id,
            )
            missing = []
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
                    action = None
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

            _recent_conversation.extend([
                {"role": "user", "content": request.message[:2000]},
                {"role": "assistant", "content": str(response)[:2000]},
            ])
            _recent_conversation = _recent_conversation[-6:]
            logger.info("Final agent response returned | agent=%s", agent_type)
            return {
                "success": True,
                "agent": agent_type,
                "response": response,
            }

        # A numeric answer to a pending parameter question is deterministic.
        pending_answer = (
            _pending_data_request is not None
            and _PENDING_ANSWER.fullmatch(request.message) is not None
        )

        fast_chat_response = _simple_chat_response(request.message)

        # Step 1: Handle obvious casual messages locally; route everything
        # else through Claude's existing classification flow.
        if fast_chat_response is not None:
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
            )

        logger.info("Selected agent: %s", agent_type)
        logger.info("Pending DATA request: %s", _pending_data_request)

        # Step 2: Route to the appropriate agent.
        if agent_type == "CHAT":

            response = chat_response or "How can I help you?"

        elif agent_type == "CODE":

            _pending_data_request = None
            response = ask_claude(request.message)

        elif agent_type == "DATA":

            data_request, missing_parameter = _merge_data_request(
                request.message,
                start_new=not pending_answer,
            )
            logger.info(
                "Merged DATA request | data_request=%s | missing_parameter=%s",
                data_request,
                missing_parameter,
            )

            if missing_parameter:
                response = (
                    "Which Project ID should I check?"
                    if missing_parameter == "project"
                    else "Which Object ID should I check?"
                )
            else:
                logger.info("Calling ask_data_agent()")
                response = ask_data_agent(data_request)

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

        return {
            "success": True,
            "agent": agent_type,
            "response": response,
        }

    except Exception:
        logger.exception("Agent request failed")

        raise HTTPException(
            status_code=500,
            detail="The AI agent could not complete the request.",
        )
