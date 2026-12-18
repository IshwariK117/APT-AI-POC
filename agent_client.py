import logging
import os
from contextvars import ContextVar
from threading import Lock
import anthropic

from config import ANTHROPIC_API_KEY, CLAUDE_MODEL, MAX_TOKENS

logger = logging.getLogger(__name__)

_client_lock = Lock()
client = None
claude_usage_context = ContextVar("claude_usage_context", default=None)
_client_api_key = None


def start_usage_tracking():
    """Start Claude usage tracking for the current request context."""
    claude_usage_context.set({
        "api_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation": 0,
        "cache_read": 0,
        "total_input_tokens": 0,
        "total_tokens": 0,
    })


def record_usage(response):
    """Add one successful Claude response to the current request total."""
    tracker = claude_usage_context.get()
    if tracker is None:
        return

    usage = response.usage
    input_tokens = usage.input_tokens or 0
    output_tokens = usage.output_tokens or 0
    cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    total_input_tokens = input_tokens + cache_creation + cache_read

    tracker["api_calls"] += 1
    tracker["input_tokens"] += input_tokens
    tracker["output_tokens"] += output_tokens
    tracker["cache_creation"] += cache_creation
    tracker["cache_read"] += cache_read
    tracker["total_input_tokens"] += total_input_tokens
    tracker["total_tokens"] += total_input_tokens + output_tokens


def log_usage_summary():
    """Log accumulated Claude usage for the current request."""
    tracker = claude_usage_context.get()
    if tracker is None:
        return

    logger.info(
        "Claude request usage summary | api_calls=%s | "
        "input_tokens=%s | output_tokens=%s | cache_creation=%s | "
        "cache_read=%s | total_input_tokens=%s | total_tokens=%s",
        tracker["api_calls"], tracker["input_tokens"],
        tracker["output_tokens"], tracker["cache_creation"],
        tracker["cache_read"], tracker["total_input_tokens"],
        tracker["total_tokens"],
    )


def _get_client():
    """Create or refresh the Anthropic client when needed or when the key changes."""
    global client, _client_api_key
    api_key = os.getenv("ANTHROPIC_API_KEY") or ANTHROPIC_API_KEY
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not configured. "
            "Configure it through the API-key endpoint first."
        )
    with _client_lock:
        # Preserve an externally injected mock `client` when `_client_api_key` is unset.
        if client is None or (_client_api_key is not None and api_key != _client_api_key):
            client = anthropic.Anthropic(api_key=api_key)
            _client_api_key = api_key
        return client


def reset_client():
    """Clear the cached Anthropic client after runtime key updates or removal."""
    global client, _client_api_key
    with _client_lock:
        client = None
        _client_api_key = None


def get_active_model():
    """Return the currently configured Claude model ID."""
    return os.getenv("CLAUDE_MODEL") or CLAUDE_MODEL


def _get_model():
    return get_active_model()


def log_claude_usage(response, purpose):
    """Log token usage returned by one Claude API response."""

    usage = response.usage
    input_tokens = usage.input_tokens or 0
    output_tokens = usage.output_tokens or 0
    cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    total_input_tokens = input_tokens + cache_creation + cache_read
    total_tokens = total_input_tokens + output_tokens

    record_usage(response)

    logger.info(
        "Claude API usage | purpose=%s | input_tokens=%s | "
        "output_tokens=%s | cache_creation=%s | cache_read=%s | "
        "total_input_tokens=%s | total_tokens=%s | stop_reason=%s",
        purpose,
        input_tokens,
        output_tokens,
        cache_creation,
        cache_read,
        total_input_tokens,
        total_tokens,
        response.stop_reason,
    )


def _cached_tools(tools):
    """Add an ephemeral cache breakpoint to the stable tool definitions."""

    if not tools:
        return tools

    cached_tools = list(tools)
    last_tool = cached_tools[-1]

    if isinstance(last_tool, dict):
        cached_last_tool = dict(last_tool)
        cached_last_tool["cache_control"] = {"type": "ephemeral"}
        cached_tools[-1] = cached_last_tool

    return cached_tools


def send_message(
    messages,
    tools,
    purpose="CODE",
    system_prompt="You are an AI coding assistant for the APT project.",
):
    logger.info("Sending request to Claude API")

    system = [
        {
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral"},
        }
    ]

    response = _get_client().messages.create(
        model=_get_model(),
        max_tokens=MAX_TOKENS,
        system=system,
        messages=messages,
        tools=_cached_tools(tools),
    )

    log_claude_usage(response, purpose)

    return response
