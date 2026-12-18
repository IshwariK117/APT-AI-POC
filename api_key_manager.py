"""Runtime-safe Anthropic API key storage for the agent service."""

import os
import tempfile
from pathlib import Path

from anthropic import Anthropic


ENV_NAME = "ANTHROPIC_API_KEY"
MODEL_ENV_NAME = "CLAUDE_MODEL"
DEFAULT_MODEL = "claude-sonnet-5-5"
ENV_PATH = Path(
    os.getenv("AGENT_ENV_FILE", Path(__file__).resolve().parent / ".env")
)


def mask_key(value: str) -> str:
    return f"{value[:7]}••••{value[-4:]}" if len(value) >= 12 else "••••"


def get_key() -> str | None:
    value = os.getenv(ENV_NAME)
    return value.strip() if value and value.strip() else None


def get_model() -> str:
    value = os.getenv(MODEL_ENV_NAME, DEFAULT_MODEL)
    return value.strip() or DEFAULT_MODEL


def validate_key(value: str) -> None:
    if not value.startswith("sk-ant-"):
        raise ValueError("Invalid Anthropic API key format.")
    Anthropic(api_key=value).models.list(limit=1)


def list_model_ids(value: str) -> list[str]:
    client = Anthropic(api_key=value)
    model_ids = []
    after_id = None
    while True:
        kwargs = {"limit": 100}
        if after_id:
            kwargs["after_id"] = after_id
        page = client.models.list(**kwargs)
        model_ids.extend(item.id for item in page.data)
        if not page.has_more or not page.data:
            break
        after_id = page.last_id
    return sorted(set(model_ids))


def _read_env() -> list[str]:
    try:
        return ENV_PATH.read_text().splitlines(keepends=True)
    except FileNotFoundError:
        return []


def save_key(value: str, model: str | None = None) -> str:
    lines = []
    replaced = False
    model_replaced = False
    for line in _read_env():
        if line.startswith(f"{ENV_NAME}="):
            lines.append(f"{ENV_NAME}={value}\n")
            replaced = True
        elif model is not None and line.startswith(f"{MODEL_ENV_NAME}="):
            lines.append(f"{MODEL_ENV_NAME}={model}\n")
            model_replaced = True
        else:
            lines.append(line)
    if not replaced:
        lines.append(f"{ENV_NAME}={value}\n")
    if model is not None and not model_replaced:
        lines.append(f"{MODEL_ENV_NAME}={model}\n")

    ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=ENV_PATH.parent, prefix=".env.")
    try:
        with os.fdopen(fd, "w") as stream:
            stream.writelines(lines)
        os.chmod(temporary, 0o600)
        os.replace(temporary, ENV_PATH)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    os.environ[ENV_NAME] = value
    if model is not None:
        os.environ[MODEL_ENV_NAME] = model
    _reset_cached_client()
    return mask_key(value)


def _reset_cached_client() -> None:
    """Invalidate the cached Anthropic client after runtime key changes."""
    from agent_client import reset_client

    reset_client()


def remove_key() -> None:
    lines = [line for line in _read_env() if not line.startswith((f"{ENV_NAME}=", f"{MODEL_ENV_NAME}="))]
    if ENV_PATH.exists():
        ENV_PATH.write_text("".join(lines))
        os.chmod(ENV_PATH, 0o600)
    os.environ.pop(ENV_NAME, None)
    os.environ.pop(MODEL_ENV_NAME, None)
    _reset_cached_client()
