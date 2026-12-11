"""LLM gateway: one function every agent uses.

* Routes each task to its model through LiteLLM (config.MODELS).
* Falls back to the next model on errors, timeouts or rate limits.
* Records latency, tokens and cost for every call (used for the UI trace + evaluation).
* call_llm_json() adds structured output: parse JSON -> validate with Pydantic -> one self-repair retry.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional, Type

import litellm
from pydantic import BaseModel, ValidationError

from .config import LLM_RETRIES, LLM_TIMEOUT, MODELS

litellm.drop_params = True          # ignore params a provider does not support
litellm.suppress_debug_info = True

# Global log of every call in this process (the notebook's evaluation reads it).
CALL_LOG: list[dict] = []


class LLMError(RuntimeError):
    """Raised when every model in a route failed."""


def _safe_cost(resp) -> float:
    try:
        return float(litellm.completion_cost(completion_response=resp) or 0.0)
    except Exception:
        return 0.0


def call_llm(
    task: str,
    messages: list[dict],
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 1500,
    model_override: Optional[str] = None,
    agent: str = "",
) -> tuple[str, dict]:
    """Call the model routed for `task`. Returns (text, trace_record)."""
    route = MODELS[task]
    candidates = [model_override] if model_override else [route["primary"], *route["fallbacks"]]
    errors = []
    for i, model in enumerate(candidates):
        t0 = time.time()
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=LLM_TIMEOUT,
            num_retries=LLM_RETRIES,
        )
        # OpenAI + Groq support JSON mode natively; Anthropic is steered by the prompt.
        if json_mode and not model.startswith("anthropic/"):
            kwargs["response_format"] = {"type": "json_object"}
        if "gpt-oss" in model:
            kwargs["reasoning_effort"] = "low"
        try:
            resp = litellm.completion(**kwargs)
            text = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            rec = {
                "agent": agent or task,
                "task": task,
                "model": model,
                "fallback_used": i > 0,
                "latency_s": round(time.time() - t0, 2),
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
                "cost_usd": round(_safe_cost(resp), 6),
                "status": "ok",
                "error": "; ".join(errors) if errors else "",
            }
            CALL_LOG.append(rec)
            return text, rec
        except Exception as e:  # noqa: BLE001 - we want to fall back on anything
            msg = f"{model}: {type(e).__name__}: {str(e)[:160]}"
            errors.append(msg)
            CALL_LOG.append({
                "agent": agent or task, "task": task, "model": model, "fallback_used": i > 0,
                "latency_s": round(time.time() - t0, 2), "prompt_tokens": 0, "completion_tokens": 0,
                "cost_usd": 0.0, "status": "error", "error": msg,
            })
    raise LLMError(f"All models failed for task '{task}': " + " | ".join(errors))


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json(text: str) -> Any:
    """Parse JSON from an LLM reply, tolerating code fences and leading/trailing prose."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # fall back to the outermost {...} or [...]
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = cleaned.find(open_c), cleaned.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse JSON from model output: {text[:200]!r}")


def call_llm_json(
    task: str,
    messages: list[dict],
    schema: Type[BaseModel],
    **kwargs,
) -> tuple[BaseModel, list[dict]]:
    """Structured output: returns a validated Pydantic object + list of trace records.

    If the first reply is not valid JSON for `schema`, the validation error is sent back to the
    model once so it can repair its answer (self-correction loop).
    """
    records = []
    text, rec = call_llm(task, messages, json_mode=True, **kwargs)
    records.append(rec)
    try:
        return schema.model_validate(parse_json(text)), records
    except (ValueError, ValidationError) as err:
        repair = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": (
                "Your reply was not valid JSON for the required schema. Error:\n"
                f"{str(err)[:800]}\nReturn ONLY the corrected JSON object, nothing else."
            )},
        ]
        text2, rec2 = call_llm(task, repair, json_mode=True, **kwargs)
        rec2["agent"] = rec2["agent"] + " (repair)"
        records.append(rec2)
        return schema.model_validate(parse_json(text2)), records
