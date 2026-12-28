from __future__ import annotations

import json
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Optional

import httpx
from dotenv import load_dotenv

DEFAULT_GOOGLE_STAGEHAND_MODEL = "google/gemini-2.5-flash"
DEFAULT_OPENROUTER_STAGEHAND_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

LLMProvider = Literal["google", "openrouter"]


def get_google_api_key(*, required: bool = False) -> Optional[str]:
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if required and not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY (or GEMINI_API_KEY) is not set in environment or .env."
        )
    return api_key


def get_openrouter_api_key(*, required: bool = False) -> Optional[str]:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_KEY") or os.getenv("OPENROUTER_API_KEY")
    if required and not api_key:
        raise EnvironmentError(
            "OPENROUTER_KEY (or OPENROUTER_API_KEY) is not set in environment or .env."
        )
    return api_key


def _extract_json_object(raw_text: str) -> Any:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for pattern in (r"\{.*\}", r"\[.*\]"):
            match = re.search(pattern, text, flags=re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    continue
        raise


def _to_openrouter_messages(
    messages: list[dict[str, Any]],
    system_prompt: Optional[str] = None,
) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    if system_prompt:
        converted.append({"role": "system", "content": system_prompt})

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        blocks = content if isinstance(content, list) else [content]
        parts: list[dict[str, Any]] = []
        for block in blocks:
            if isinstance(block, str):
                parts.append({"type": "text", "text": block})
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text":
                    parts.append({"type": "text", "text": block.get("text", "")})
                elif btype == "image":
                    mime = block.get("mime_type", "image/png")
                    data = block.get("data", "")
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{data}"},
                        }
                    )
        if len(parts) == 1 and parts[0]["type"] == "text":
            converted.append({"role": role, "content": parts[0]["text"]})
        elif parts:
            converted.append({"role": role, "content": parts})
        else:
            converted.append({"role": role, "content": ""})
    return converted


def build_stagehand_openrouter_callback(
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout_seconds: float = 90.0,
) -> tuple[Callable[[Any], Awaitable[dict[str, Any]]], str]:
    """Create a Stagehand `LLMGenerateCallback` backed by OpenRouter."""
    resolved_key = api_key or get_openrouter_api_key(required=True)
    resolved_model = model or os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_STAGEHAND_MODEL)

    async def generate(params: Any) -> dict[str, Any]:
        req = (
            params.model_dump(mode="json", by_alias=True, exclude_none=True)
            if hasattr(params, "model_dump")
            else dict(params)
        )
        system_prompt = req.get("system_prompt") or ""
        response_format = req.get("response_format") or {}
        is_structured = response_format.get("type") == "json_schema"
        schema: dict[str, Any] = {}
        if is_structured:
            schema = response_format.get("schema") or response_format.get("schema_") or {}
            system_prompt = (
                f"{system_prompt}\n\n"
                "Return ONLY a single top-level JSON object `{...}` matching this JSON Schema "
                "(no markdown fences, no commentary):\n"
                f"{json.dumps(schema)}"
            ).strip()

        messages = _to_openrouter_messages(req.get("messages", []), system_prompt or None)
        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "temperature": req.get("temperature", 0),
        }
        if is_structured:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_format.get("name") or "stagehand_response",
                    "schema": schema,
                },
            }

        headers = {
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            if resp.status_code == 400 and is_structured:
                payload["response_format"] = {"type": "json_object"}
                resp = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                )
            if resp.status_code == 400 and "response_format" in payload:
                payload.pop("response_format", None)
                resp = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"OpenRouter Stagehand call failed ({resp.status_code}): {resp.text[:300]}"
                )
            data = resp.json()

        choices = data.get("choices") or []
        raw_text = ""
        stop_reason = "stop"
        if choices:
            msg = choices[0].get("message") or {}
            raw_text = (msg.get("content") or "").strip()
            stop_reason = choices[0].get("finish_reason") or "stop"

        raw_usage = data.get("usage") or {}
        usage = {
            "input_tokens": int(raw_usage.get("prompt_tokens", 0)),
            "output_tokens": int(raw_usage.get("completion_tokens", 0)),
            "total_tokens": int(raw_usage.get("total_tokens", 0)),
        }

        if is_structured:
            parsed = _extract_json_object(raw_text)
            if isinstance(parsed, list):
                parsed = {"elements": parsed}
            return {
                "role": "assistant",
                "content": [{"type": "text", "text": json.dumps(parsed)}],
                "stop_reason": stop_reason,
                "usage": usage,
                "output_format": "json_schema",
                "structured_content": parsed,
            }

        return {
            "role": "assistant",
            "content": [{"type": "text", "text": raw_text}],
            "stop_reason": stop_reason,
            "usage": usage,
            "output_format": "text",
        }

    return generate, resolved_model


def resolve_stagehand_model_config(
    *,
    primary_provider: LLMProvider = "google",
    google_api_key: Optional[str] = None,
    google_model: Optional[str] = None,
    openrouter_api_key: Optional[str] = None,
    openrouter_model: Optional[str] = None,
    required: bool = True,
) -> tuple[Any, Optional[str], str]:
    """Return `(stagehand_model, stagehand_api_key, engine_label)` for `Stagehand.create(...)`."""
    resolved_google_key = google_api_key or get_google_api_key(required=False)
    resolved_openrouter_key = openrouter_api_key or get_openrouter_api_key(required=False)

    raw_google_model = (
        google_model
        or os.getenv("STAGEHAND_GOOGLE_MODEL")
        or os.getenv("GEMINI_MODEL")
        or DEFAULT_GOOGLE_STAGEHAND_MODEL
    )
    if "/" not in raw_google_model:
        raw_google_model = f"google/{raw_google_model}"

    if primary_provider == "openrouter" and resolved_openrouter_key:
        cb, model_name = build_stagehand_openrouter_callback(
            api_key=resolved_openrouter_key,
            model=openrouter_model,
        )
        return cb, None, f"OpenRouter ({model_name})"

    if resolved_google_key:
        return raw_google_model, resolved_google_key, f"Google ({raw_google_model})"

    if resolved_openrouter_key:
        cb, model_name = build_stagehand_openrouter_callback(
            api_key=resolved_openrouter_key,
            model=openrouter_model,
        )
        return cb, None, f"OpenRouter ({model_name})"

    if not required:
        return None, None, "None (DOM-only mode)"

    raise EnvironmentError(
        "No LLM API key found for Stagehand. Set GOOGLE_API_KEY (or GEMINI_API_KEY) "
        "or OPENROUTER_KEY in your environment or .env file."
    )


def format_observed_items(items: list[Any]) -> str:
    if not items:
        return "(none observed)"
    lines: list[str] = []
    for idx, item in enumerate(items, start=1):
        desc = getattr(item, "description", "") or ""
        method = getattr(item, "method", "") or ""
        selector = getattr(item, "selector", "") or ""
        args = getattr(item, "arguments", None) or []
        lines.append(
            f"  [{idx}] desc={desc!r} | method={method!r} | selector={selector!r} | args={args!r}"
        )
    return "\n".join(lines)


def format_act_result(res: Any) -> str:
    data = getattr(res, "data", res)
    success = getattr(data, "success", None)
    message = getattr(data, "message", "") or getattr(data, "action_description", "") or ""
    return f"success={success} | message={message!r}"
