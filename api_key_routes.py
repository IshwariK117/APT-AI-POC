"""FastAPI routes for runtime Anthropic API-key configuration."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, SecretStr

import time

from anthropic import Anthropic
from api_key_manager import DEFAULT_MODEL, get_key, get_model, mask_key, remove_key, save_key, validate_key


router = APIRouter(prefix="/agent", tags=["AI settings"])
MODEL_CHOICES = [
    "claude-opus-4-5",
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
]
_MODEL_CACHE_TTL = 300
_model_cache: tuple[str, float, list[str]] | None = None


class ApiKeyRequest(BaseModel):
    api_key: SecretStr
    model: str = DEFAULT_MODEL


@router.get("/api-key/status")
def api_key_status():
    key = get_key()
    return {
        "configured": bool(key),
        "provider": "anthropic",
        "model": get_model(),
        **({"masked_key": mask_key(key)} if key else {}),
    }


@router.post("/api-key")
def configure_api_key(request: ApiKeyRequest):
    value = request.api_key.get_secret_value().strip()
    model = request.model.strip()
    if not model:
        raise HTTPException(status_code=400, detail="A Claude model must be selected.")
    try:
        validate_key(value)
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail="Anthropic API key validation failed.",
        ) from error
    return {
        "success": True,
        "provider": "anthropic",
        "masked_key": save_key(value, model),
        "model": model,
    }


@router.get("/models")
def available_models():
    global _model_cache
    key = get_key()
    if not key:
        return {"models": MODEL_CHOICES, "configured": False, "selected_model": get_model()}
    cache_key = key[-8:]
    if _model_cache and _model_cache[0] == cache_key and time.monotonic() - _model_cache[1] < _MODEL_CACHE_TTL:
        return {"models": _model_cache[2], "configured": True, "selected_model": get_model()}
    try:
        client = Anthropic(api_key=key)
        values = []
        after_id = None
        while True:
            kwargs = {"limit": 100}
            if after_id:
                kwargs["after_id"] = after_id
            page = client.models.list(**kwargs)
            values.extend(item.id for item in page.data)
            if not page.has_more or not page.data:
                break
            after_id = page.last_id
        values = sorted(set(values))
        _model_cache = (cache_key, time.monotonic(), values)
    except Exception as error:
        raise HTTPException(status_code=502, detail="Unable to load available Claude models.") from error
    return {"models": values, "configured": True, "selected_model": get_model()}


@router.delete("/api-key")
def delete_api_key():
    remove_key()
    return {"success": True}
