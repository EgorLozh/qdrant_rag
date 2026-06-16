from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any

from openai import BadRequestError, OpenAI

from scripts.config import env, require_env

logger = logging.getLogger(__name__)

# o-series / gpt-5:* часто не принимают temperature != default
_NO_TEMPERATURE_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def _parse_temperature() -> float | None:
    raw = env("OPENAI_TEMPERATURE", "").strip()
    if not raw or raw.lower() in {"default", "none", "omit"}:
        return None
    return float(raw)


def _model_prefers_default_temperature(model: str) -> bool:
    name = model.lower()
    return any(name.startswith(prefix) for prefix in _NO_TEMPERATURE_PREFIXES)


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            return json.loads(match.group())
        raise


class OpenAIHelper:
    def __init__(self) -> None:
        self.client = OpenAI(api_key=require_env("OPENAI_API_KEY"))
        self.generation_model = env("OPENAI_MODEL_GENERATION", "gpt-4o-mini")
        self.judge_model = env("OPENAI_MODEL_JUDGE", "gpt-4o")
        self.default_temperature = _parse_temperature()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._usage_lock = threading.Lock()

    def _resolve_temperature(self, model: str, temperature: float | None) -> float | None:
        if temperature is not None:
            return temperature
        if self.default_temperature is not None:
            return self.default_temperature
        if _model_prefers_default_temperature(model):
            return None
        return 0.0

    def chat_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float | None = None,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        model = model or self.generation_model
        resolved_temp = self._resolve_temperature(model, temperature)
        use_json_format = True
        last_error: Exception | None = None

        for attempt in range(max_retries):
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if resolved_temp is not None:
                kwargs["temperature"] = resolved_temp
            if use_json_format:
                kwargs["response_format"] = {"type": "json_object"}

            try:
                response = self.client.chat.completions.create(**kwargs)
                usage = response.usage
                if usage:
                    with self._usage_lock:
                        self.total_prompt_tokens += usage.prompt_tokens or 0
                        self.total_completion_tokens += usage.completion_tokens or 0
                content = response.choices[0].message.content or "{}"
                return _extract_json(content)
            except BadRequestError as exc:
                last_error = exc
                msg = str(exc).lower()
                if "temperature" in msg and resolved_temp is not None:
                    logger.warning("Model %s: omitting temperature", model)
                    resolved_temp = None
                    continue
                if use_json_format and (
                    "response_format" in msg or "json_object" in msg
                ):
                    logger.warning("Model %s: omitting response_format", model)
                    use_json_format = False
                    continue
                wait = 2**attempt
                logger.warning("OpenAI retry %s/%s: %s", attempt + 1, max_retries, exc)
                time.sleep(wait)
            except Exception as exc:
                last_error = exc
                wait = 2**attempt
                logger.warning("OpenAI retry %s/%s: %s", attempt + 1, max_retries, exc)
                time.sleep(wait)

        raise RuntimeError(f"OpenAI request failed: {last_error}") from last_error

    def usage_summary(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }
