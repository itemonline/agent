"""
LLM call, retry, pricing, and usage-event logic for the main loop.

Handles model pricing estimation, cost tracking, per-call retry with backoff,
and real-time usage event emission.
Extracted from loop.py to keep the main loop orchestrator focused.
"""

from __future__ import annotations

import json
import pathlib
import queue
import time
from typing import Any, Dict, List, Optional, Tuple

import logging

from ouroboros.llm import LLMClient, LocalContextTooLargeError, add_usage
from ouroboros.context_compaction import compact_tool_history
from ouroboros.observability import new_call_id, new_execution_id, persist_call
from ouroboros.pricing import emit_llm_usage_event, estimate_cost, infer_model_category
from ouroboros.utils import append_jsonl, emit_log_event, sanitize_tool_result_for_log, utc_now_iso

log = logging.getLogger(__name__)

MAIN_LOOP_MAX_TOKENS = 28_000
# Conservative floor: never go below this even when squeezing.
_CONTEXT_OVERFLOW_MIN_TOKENS = 4_096


def _extract_input_tokens_from_error(e: Exception) -> Optional[int]:
    """Try to recover the reported input-token count from a context-overflow error.

    Providers phrase this differently; the most common patterns are:
      "You passed N input tokens..."  (Anthropic / openai-compatible / LiteLLM)
      "N input tokens..."
      "input tokens.*N"
    """
    import re
    text = " ".join(str(e).lower().split())
    # "you passed N input tokens"
    m = re.search(r"(\d+)\s*input\s*tokens", text)
    if m:
        return int(m.group(1))
    # "N tokens and requested"
    m = re.search(r"passed\s+(\d+)\s+tokens\s+and\s+requested", text)
    if m:
        return int(m.group(1))
    return None


def _compute_retry_max_tokens(e: Exception) -> Optional[int]:
    """Derive a safe max_tokens for the retry from the overflow error text.

    Strategy: extract the reported input count from the error, subtract from a
    conservative context-window ceiling, and clamp to a sensible range.

    We use 206_848 (Eltex-Coder-Senior ceiling) as the reference because that
    is the tightest known runtime ceiling. Providers with larger windows will
    simply ignore a lower max_tokens.
    """
    input_tokens = _extract_input_tokens_from_error(e)
    if input_tokens is None:
        return None
    ceiling = 206_848
    margin = 1_000  # leave headroom for provider rounding
    safe = ceiling - input_tokens - margin
    if safe < _CONTEXT_OVERFLOW_MIN_TOKENS:
        return None  # nothing useful we can do
    return min(safe, MAIN_LOOP_MAX_TOKENS)


def _is_context_overflow_error(e: Exception) -> bool:
    """Check if an LLM error is caused by context/token limit overflow.

    Uses only literal substrings that actually appear in real provider errors.
    Regex patterns with .* would never match via `in` (literal match),
    so we use re.search for patterns and exact literals for simple strings.
    """
    import re
    error_str = " ".join(str(e).lower().split())
    # Literal substrings that appear in real overflow errors from providers
    literal_sigs = [
        "context length",
        "input tokens",
        "max_tokens",
        "too many tokens",
        "exceeds",
        "you passed",
        "requested",
    ]
    if any(sig in error_str for sig in literal_sigs):
        return True
    # Regex patterns (only reached if literals didn't match)
    regex_sigs = [
        r"max\s*.*\s*tokens",
        r"passed\s*\d+\s+tokens\s+and\s+requested",
    ]
    return any(re.search(sig, error_str) for sig in regex_sigs)


def _emit_live_log(event_queue: Optional[queue.Queue], payload: Dict[str, Any]) -> None:
    """Thin wrapper around the SSOT helper — keeps the call-site signature stable."""
    emit_log_event(
        event_queue,
        {"ts": utc_now_iso(), **payload},
        log_label="LLM live",
    )


def _short_error_text(value: Any, limit: int = 220) -> str:
    text = " ".join(str(value or "").split()).strip()
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _remember_llm_call(
    usage: Dict[str, Any],
    *,
    llm_call_id: str,
    execution_id: str,
    round_id: str,
    round_idx: int,
    attempt: int,
    model: str,
    display_model: str,
    provider: str,
    request_ref: Dict[str, Any],
    response_ref: Dict[str, Any],
) -> None:
    call_meta = {
        "llm_call_id": llm_call_id,
        "execution_id": execution_id,
        "round_id": round_id,
        "round": round_idx,
        "attempt": attempt,
        "model": model,
        "resolved_model": display_model,
        "provider": provider,
        "request_ref": request_ref.get("manifest_ref") if request_ref else None,
        "response_ref": response_ref.get("manifest_ref") if response_ref else None,
    }
    usage["_last_llm_call_meta"] = call_meta
    usage.setdefault("llm_call_refs", []).append(call_meta)


def _normalize_usage_cost(
    usage: Dict[str, Any],
    *,
    model: str,
    use_local: bool,
) -> tuple[float, str, str, bool]:
    provider_reported_cost = bool(usage.get("cost"))
    cost = float(usage.get("cost") or 0)
    display_model = str(usage.get("resolved_model") or model)
    provider = "local" if use_local else str(usage.get("provider") or "openrouter")
    if use_local:
        cost = 0.0
        display_model = f"{model} (local)"
    elif cost == 0.0:
        cost = estimate_cost(
            display_model,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            int(usage.get("cached_tokens") or 0),
            int(usage.get("cache_write_tokens") or 0),
            usage.get("prompt_cache_ttl"),
        )
    usage["cost"] = cost
    cost_estimated = bool(usage.get("cost_estimated")) or (bool(cost) and not provider_reported_cost)
    return cost, display_model, provider, cost_estimated


def call_llm_with_retry(
    llm: LLMClient,
    messages: List[Dict[str, Any]],
    model: str,
    tools: Optional[List[Dict[str, Any]]],
    effort: str,
    max_retries: int,
    drive_logs: pathlib.Path,
    task_id: str,
    round_idx: int,
    event_queue: Optional[queue.Queue],
    accumulated_usage: Dict[str, Any],
    task_type: str = "",
    use_local: bool = False,
) -> Tuple[Optional[Dict[str, Any]], float]:
    """
    Call LLM with retry logic, usage tracking, and event emission.

    Returns:
        (response_message, cost) on success
        (None, 0.0) on failure after max_retries
    """
    msg = None
    last_error: Optional[Exception] = None
    drive_root = pathlib.Path(drive_logs).parent
    execution_id = str(accumulated_usage.setdefault("execution_id", new_execution_id()))
    round_id = f"{execution_id}:round:{round_idx}"
    # On overflow retries, dynamically reduce max_tokens based on the
    # reported input token count from the error (computed at runtime).
    retry_max_tokens: Optional[int] = None

    for attempt in range(max_retries):
        llm_call_id = new_call_id("llm")
        request_ref: Dict[str, Any] = {}
        try:
            _emit_live_log(event_queue, {
                "type": "llm_round_started",
                "task_id": task_id,
                "task_type": task_type,
                "execution_id": execution_id,
                "round_id": round_id,
                "llm_call_id": llm_call_id,
                "round": round_idx,
                "attempt": attempt + 1,
                "model": model,
                "reasoning_effort": effort,
                "use_local": bool(use_local),
            })
            effective_max_tokens = retry_max_tokens if retry_max_tokens is not None else MAIN_LOOP_MAX_TOKENS
            kwargs = {
                "messages": messages,
                "model": model,
                "reasoning_effort": effort,
                "max_tokens": effective_max_tokens,
                "use_local": use_local,
            }
            if tools:
                kwargs["tools"] = tools
            try:
                request_ref = persist_call(
                    drive_root,
                    task_id=task_id,
                    call_id=f"{llm_call_id}_request",
                    call_type="llm_request",
                    payload={
                        "messages": messages,
                        "tools": tools or [],
                        "model": model,
                        "reasoning_effort": effort,
                        "max_tokens": MAIN_LOOP_MAX_TOKENS,
                        "use_local": bool(use_local),
                    },
                    manifest={
                        "execution_id": execution_id,
                        "round_id": round_id,
                        "llm_call_id": llm_call_id,
                        "round": round_idx,
                        "attempt": attempt + 1,
                        "model": model,
                        "reasoning_effort": effort,
                    },
                )
            except Exception:
                log.debug("Failed to persist LLM request observability payload", exc_info=True)
            resp_msg, usage = llm.chat(**kwargs)
            msg = resp_msg
            accumulated_usage.pop("_last_llm_error", None)

            cost, display_model, provider, cost_estimated = _normalize_usage_cost(
                usage,
                model=model,
                use_local=use_local,
            )
            add_usage(accumulated_usage, usage)
            response_ref: Dict[str, Any] = {}
            try:
                response_ref = persist_call(
                    drive_root,
                    task_id=task_id,
                    call_id=f"{llm_call_id}_response",
                    call_type="llm_response",
                    payload={
                        "message": msg,
                        "usage": usage,
                    },
                    manifest={
                        "execution_id": execution_id,
                        "round_id": round_id,
                        "llm_call_id": llm_call_id,
                        "round": round_idx,
                        "attempt": attempt + 1,
                        "model": model,
                        "resolved_model": display_model,
                        "provider": provider,
                    },
                )
            except Exception:
                log.debug("Failed to persist LLM response observability payload", exc_info=True)
            _remember_llm_call(
                accumulated_usage,
                llm_call_id=llm_call_id,
                execution_id=execution_id,
                round_id=round_id,
                round_idx=round_idx,
                attempt=attempt + 1,
                model=model,
                display_model=display_model,
                provider=provider,
                request_ref=request_ref,
                response_ref=response_ref,
            )

            category = task_type if task_type in ("evolution", "consciousness", "review", "summarize") else "task"
            emit_llm_usage_event(
                event_queue,
                task_id,
                display_model,
                usage,
                cost,
                category,
                provider=provider,
                source="loop",
                cost_estimated=cost_estimated,
            )

            tool_calls = msg.get("tool_calls") or []
            content = msg.get("content")
            if not tool_calls and (not content or not content.strip()):
                finish_reason = msg.get("finish_reason") or msg.get("stop_reason")
                is_provider_glitch = finish_reason is None
                event_type = "provider_incomplete_response" if is_provider_glitch else "llm_empty_response"
                log_msg = (
                    "Provider returned incomplete response (finish_reason=null)"
                    if is_provider_glitch
                    else "LLM returned empty response (no content, no tool_calls)"
                )
                _emit_live_log(event_queue, {
                    "type": event_type,
                    "task_id": task_id,
                    "task_type": task_type,
                    "execution_id": execution_id,
                    "round_id": round_id,
                    "llm_call_id": llm_call_id,
                    "round": round_idx,
                    "attempt": attempt + 1,
                    "model": model,
                    "finish_reason": finish_reason,
                })
                log.warning("%s, attempt %d/%d", log_msg, attempt + 1, max_retries)

                append_jsonl(drive_logs / "events.jsonl", {
                    "ts": utc_now_iso(), "type": event_type,
                    "task_id": task_id,
                    "execution_id": execution_id,
                    "round_id": round_id,
                    "llm_call_id": llm_call_id,
                    "round": round_idx, "attempt": attempt + 1,
                    "model": model,
                    "raw_content": repr(content)[:500] if content else None,
                    "raw_tool_calls": repr(tool_calls)[:500] if tool_calls else None,
                    "finish_reason": finish_reason,
                    "request_ref": request_ref.get("manifest_ref") if request_ref else None,
                    "response_ref": response_ref.get("manifest_ref") if response_ref else None,
                })
                accumulated_usage["_last_llm_error"] = _short_error_text(log_msg)
                accumulated_usage["result_status"] = "infra_failed" if is_provider_glitch else "failed"
                accumulated_usage["reason_code"] = event_type

                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return None, cost

            accumulated_usage.pop("result_status", None)
            accumulated_usage.pop("reason_code", None)
            accumulated_usage["rounds"] = accumulated_usage.get("rounds", 0) + 1

            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            cached_tokens = int(usage.get("cached_tokens") or 0)
            cache_write_tokens = int(usage.get("cache_write_tokens") or 0)
            prompt_cache_ttl = str(usage.get("prompt_cache_ttl") or "")
            cache_hit_rate = (cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
            _round_event = {
                "ts": utc_now_iso(), "type": "llm_round",
                "task_id": task_id,
                "execution_id": execution_id,
                "round_id": round_id,
                "llm_call_id": llm_call_id,
                "round": round_idx, "model": display_model,
                "reasoning_effort": effort,
                "provider": provider,
                "source": "loop",
                "model_category": infer_model_category(display_model),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "cache_write_tokens": cache_write_tokens,
                "prompt_cache_ttl": prompt_cache_ttl,
                "cache_hit_rate": cache_hit_rate,
                "cost_usd": cost,
                "request_ref": request_ref.get("manifest_ref") if request_ref else None,
                "response_ref": response_ref.get("manifest_ref") if response_ref else None,
            }
            _emit_live_log(event_queue, {
                "type": "llm_round_finished",
                "task_id": task_id,
                "task_type": task_type,
                "execution_id": execution_id,
                "round_id": round_id,
                "llm_call_id": llm_call_id,
                "round": round_idx,
                "attempt": attempt + 1,
                "model": display_model,
                "reasoning_effort": effort,
                "prompt_tokens": _round_event["prompt_tokens"],
                "completion_tokens": _round_event["completion_tokens"],
                "cached_tokens": _round_event["cached_tokens"],
                "cache_write_tokens": _round_event["cache_write_tokens"],
                "prompt_cache_ttl": _round_event["prompt_cache_ttl"],
                "cost_usd": cost,
                "response_kind": "tool_calls" if tool_calls else "message",
                "tool_call_count": len(tool_calls),
                "has_text": bool(content and str(content).strip()),
            })
            append_jsonl(drive_logs / "events.jsonl", _round_event)
            return msg, cost

        except Exception as e:
            last_error = e
            safe_error = sanitize_tool_result_for_log(repr(e))
            _emit_live_log(event_queue, {
                "type": "llm_round_error",
                "task_id": task_id,
                "task_type": task_type,
                "execution_id": execution_id,
                "round_id": round_id,
                "llm_call_id": llm_call_id,
                "round": round_idx,
                "attempt": attempt + 1,
                "model": model,
                "error": safe_error,
            })
            append_jsonl(drive_logs / "events.jsonl", {
                "ts": utc_now_iso(), "type": "llm_api_error",
                "task_id": task_id,
                "execution_id": execution_id,
                "round_id": round_id,
                "llm_call_id": llm_call_id,
                "round": round_idx, "attempt": attempt + 1,
                "model": model, "error": safe_error,
                "request_ref": request_ref.get("manifest_ref") if request_ref else None,
            })
            accumulated_usage["_last_llm_error"] = _short_error_text(safe_error)
            accumulated_usage["result_status"] = "infra_failed"
            accumulated_usage["reason_code"] = "llm_api_error"

            is_context_overflow = isinstance(e, LocalContextTooLargeError) or _is_context_overflow_error(e)

            if is_context_overflow:
                append_jsonl(drive_logs / "events.jsonl", {
                    "ts": utc_now_iso(),
                    "type": "local_context_overflow" if isinstance(e, LocalContextTooLargeError) else "remote_context_overflow",
                    "task_id": task_id,
                    "execution_id": execution_id,
                    "round_id": round_id,
                    "llm_call_id": llm_call_id,
                    "round": round_idx,
                    "attempt": attempt + 1,
                    "model": model,
                    "error": safe_error,
                })

                if isinstance(e, LocalContextTooLargeError):
                    # Local models have no retry surface — they hard-fail
                    break

                # Remote provider overflow: try compaction + dynamic max_tokens + retry
                if attempt < max_retries - 1:
                    keep = max(10, 6 - attempt * 2)
                    log.warning(
                        "Context overflow on attempt %d/%d — compacting to keep_recent=%d and retrying",
                        attempt + 1, max_retries, keep,
                    )
                    messages = compact_tool_history(messages, keep_recent=keep)
                    # Also compute a safe max_tokens from the error's reported input count
                    computed = _compute_retry_max_tokens(e)
                    if computed is not None:
                        retry_max_tokens = computed
                        log.warning(
                            "Overflow retry: reducing max_tokens from %d to %d",
                            MAIN_LOOP_MAX_TOKENS, computed,
                        )

            if not is_context_overflow and attempt < max_retries - 1:
                time.sleep(min(2 ** attempt * 2, 30))

    return None, 0.0
