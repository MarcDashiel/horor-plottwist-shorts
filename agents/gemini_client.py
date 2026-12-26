"""Shared Gemini API client with v1beta, timeout protection, and smart model fallback."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

# Prioritize smarter storytelling models available on Free Tier first
TEXT_MODEL_CHAIN = [
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]


def get_gemini_api_key() -> str:
    """Resolve GEMINI_API_KEY from env first, optional local config.json second."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    cfg_path = Path(__file__).resolve().parent.parent / "config.json"
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            key = str(data.get("gemini_api_key", "")).strip()
            if key:
                return key
        except Exception:
            pass
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Export GEMINI_API_KEY in environment or GitHub Secrets."
    )


def get_client(timeout_ms: int = 60000) -> genai.Client:
    return genai.Client(
        api_key=get_gemini_api_key(),
        http_options=types.HttpOptions(api_version="v1beta", timeout=timeout_ms),
    )


def generate_text_with_fallback(
    prompt: str | list[Any],
    *,
    system_instruction: str | None = None,
    models: list[str] | None = None,
    max_retries: int = 2,
) -> tuple[str, str]:
    """Call Gemini text/multimodal models with automatic 429/503/504 fallback."""
    client = get_client()
    chain = models or TEXT_MODEL_CHAIN
    last_err: Exception | None = None

    for model_name in chain:
        for attempt in range(max_retries):
            try:
                config: dict[str, Any] = {}
                if system_instruction:
                    config["system_instruction"] = system_instruction
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config or None,
                )
                text = (resp.text or "").strip()
                if text:
                    return text, model_name
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if any(
                    code in msg
                    for code in ("429", "503", "504", "quota", "overloaded", "unavailable", "deadline")
                ):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                break
    raise RuntimeError(f"All Gemini text models failed: {last_err}")


def extract_json_block(raw_text: str) -> Any:
    """Robustly parse JSON from an LLM response (handles ```json fences or surrounding prose)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        # Fallback: slice from first '{' or '[' to last '}' or ']'
        start_obj, start_arr = cleaned.find("{"), cleaned.find("[")
        starts = [i for i in (start_obj, start_arr) if i != -1]
        if starts:
            s = min(starts)
            end = max(cleaned.rfind("}"), cleaned.rfind("]"))
            if end > s:
                return json.loads(cleaned[s : end + 1])
        raise
