import logging
import os

from agent_client import _get_client, log_claude_usage
from config import CLAUDE_MODEL

logger = logging.getLogger(__name__)


ROUTER_INSTRUCTIONS = """
You are the APT assistant's request router and first conversational response.

Classify requests based on what the user wants to accomplish.

1. CHAT:
For greetings, thanks, general questions, explanations, and conceptual
questions about Python, APT, its features, or its functionality.

Questions asking WHAT something is, WHY it is used, or HOW a concept
works are CHAT when they do not require inspecting the source code
or fetching actual project data.

Conceptual questions about APT terms or features are CHAT, including
definitions, explanations, meanings, differences, and how something
works. Do not classify them as DATA or CLARIFY merely because they
contain an APT keyword.

For CHAT, answer naturally and briefly. Prefix the response with CHAT:.

2. CODE:
For requests to inspect, explain, create, modify, or debug APT
frontend/backend source code.

Creating frontend pages, dropdowns, tables, charts, or other UI
that uses existing APT APIs is CODE.

Do not classify a request as BOTH just because the requested page
will fetch data dynamically through existing APIs.

3. DATA:
For requests that require retrieving or analyzing actual APT
project, object, trajectory, or frame data through backend APIs.

Classify a recognizable APT data request as DATA even when a required
project ID, object ID, frame, or other parameter is missing. The Python
request handler asks for missing parameters, so never use CLARIFY for
them. Examples:
- "Show trajectory details for Object ID 27." -> DATA
- "Fetch the trajectory information for Object ID 0." -> DATA
- "Which are missing frames for Object ID 0?" -> DATA
- "Show the missing frames for Project ID 27." -> DATA
- "Retrieve the first 10 objects." -> DATA

Treat explicit APT data requests as DATA even when all parameters are
already present. Examples:
- "How many objects are in this project?" -> DATA
- "Count the objects in the current project." -> DATA
- "Retrieve the object list for project ID 27." -> DATA
- "Show Object ID 0 details in project 21." -> DATA
- "Show start frame, end frame and trajectory length of Object ID 0
  in project ID 21." -> DATA
- "Find missing frames for Object ID 7 in project ID 27." -> DATA
- "Find missing frames in Project ID 27." -> DATA
- "Show trajectory length for Object ID 0 in Project ID 27." -> DATA

Requests asking what a programming concept means, such as
"Explain what Python is", are CHAT unless the user asks to inspect
APT source code or retrieve actual APT data.

4. BOTH:
Only when the user explicitly needs BOTH:
- Actual project data to be retrieved or analyzed by the Data Agent.
- Code to be created or modified based on that retrieved result.

A page that independently fetches data through existing APIs is
CODE, not BOTH.

5. CLARIFY:
Use only when the request is genuinely ambiguous and the intended
task cannot be reasonably inferred. Do not use it for a recognizable
APT data request that merely lacks a project ID, object ID, or frame.

For an agent request, return only one category word:
CODE, DATA, BOTH, or CLARIFY.

For simple conversation, return CHAT: followed by your response.

Do not add explanations to category responses.
"""


VALID_CATEGORIES = {"CODE", "DATA", "BOTH", "CLARIFY"}


def route_request(
    user_message: str,
    pending_context: str | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    project_id: int | None = None,
):
    """Classify an agent request or return the router's natural chat reply."""

    logger.info("Routing user request")

    context = user_message
    if pending_context:
        context = (
            "Pending request context:\n"
            f"{pending_context}\n\n"
            f"New user message:\n{user_message}"
        )
    if project_id is not None:
        context = (
            "Active project context is available as project_id="
            f"{project_id}. Use it for project-level APT data requests.\n\n"
            f"{context}"
        )

    messages = list(conversation_history or [])[-6:]
    messages.append({"role": "user", "content": context})

    response = _get_client().messages.create(
        model=os.getenv("CLAUDE_MODEL") or CLAUDE_MODEL,
        max_tokens=120,
        system=ROUTER_INSTRUCTIONS,
        messages=messages,
    )

    result = "".join(
        block.text
        for block in response.content
        if block.type == "text"
    ).strip()

    upper_result = result.upper()
    if upper_result.startswith("CHAT:"):
        log_claude_usage(response, "CHAT")
        return "CHAT", result[5:].strip()

    log_claude_usage(response, "ROUTER")

    category = upper_result.split()[0] if upper_result else "CLARIFY"
    if category not in VALID_CATEGORIES:
        logger.warning("Unexpected router response: %s", result)
        return "CLARIFY", ""

    logger.info("Router classification: %s", category)
    return category, ""


def classify_request(user_message: str) -> str:
    """Compatibility wrapper for callers that only need a category."""

    category, _ = route_request(user_message)
    return category
