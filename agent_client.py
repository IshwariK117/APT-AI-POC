import logging
import os
import anthropic

from config import ANTHROPIC_API_KEY, CLAUDE_MODEL, MAX_TOKENS

logger = logging.getLogger(__name__)

client = None


def _get_client():
    """Create the Anthropic client only when an agent request needs it."""
    global client
    if client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY") or ANTHROPIC_API_KEY
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not configured. "
                "Configure it through the API-key endpoint first."
            )
        client = anthropic.Anthropic(api_key=api_key)
    return client


def _get_model():
    return os.getenv("CLAUDE_MODEL") or CLAUDE_MODEL


def log_claude_usage(response, purpose):
    """Log token usage returned by one Claude API response."""

    usage = response.usage
    logger.info(
        "Claude API usage | purpose=%s | input_tokens=%s | "
        "output_tokens=%s | cache_creation=%s | cache_read=%s | "
        "stop_reason=%s",
        purpose,
        usage.input_tokens,
        usage.output_tokens,
        getattr(usage, "cache_creation_input_tokens", 0),
        getattr(usage, "cache_read_input_tokens", 0),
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
