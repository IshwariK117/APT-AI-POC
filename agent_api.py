
import logging
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from main import ask_claude
from request_router import route_request
from data_agent.data_main import ask_data_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

_pending_data_request: dict[str, object] | None = None
_recent_conversation: list[dict[str, str]] = []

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
    global _pending_data_request, _recent_conversation

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty.",
        )

    try:
        logger.info("Received frontend agent request")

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
