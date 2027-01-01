import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import httpx
from pydantic import ValidationError

from src.service.guardrails import check_grounding
from src.service.prompts import SYSTEM_PROMPT, build_user_prompt
from src.service.providers import RawResponse, live_extract, mock_extract
from src.service.schema import (
    ClinicalExtraction,
    NoteExtractionResult,
    NoteMetrics,
    safe_fallback_extraction,
)

ProviderFn = Callable[[dict, str, str], RawResponse]

# Estimated USD per 1M tokens (input, output); priority-model is a DeepSeek-capable router combo alias.
PRICING_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    "mock-de-v1": (0.0, 0.0),
    "priority-model": (0.50, 1.50),
}
DEFAULT_PRICING_PER_1M = (0.50, 1.50)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
NON_RETRYABLE_STATUS = {401, 403, 429, 503}

def resolve_provider(mode: str) -> tuple[str, ProviderFn]:
    if mode == "mock":
        return "mock", mock_extract
    if mode == "live":
        return "live", live_extract
    if mode == "auto":
        has_live_config = bool(os.getenv("NINE_ROUTER_BASE_URL") and os.getenv("NINE_ROUTER_API_KEY"))
        return ("live", live_extract) if has_live_config else ("mock", mock_extract)
    raise ValueError(f"Unsupported provider mode: {mode}")


def estimate_cost_usd(input_tokens: int, output_tokens: int, model: str) -> float:
    input_rate, output_rate = PRICING_PER_1M_TOKENS.get(model, DEFAULT_PRICING_PER_1M)
    cost = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    return round(cost, 6)


def strip_code_fence(text: str) -> str:
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    match = CODE_FENCE_RE.match(cleaned)
    return match.group(1).strip() if match else cleaned


def extract_note(
    note: dict,
    provider_fn: ProviderFn,
    max_retries: int = 2,
    output_lang: str = "de",
) -> NoteExtractionResult:
    start = time.perf_counter()
    total_input_tokens = 0
    total_output_tokens = 0
    last_provider = (
        "live" if provider_fn is live_extract else ("mock" if provider_fn is mock_extract else "custom")
    )
    last_model = (
        os.getenv("NINE_ROUTER_MODEL", "priority-model")
        if provider_fn is live_extract
        else ("mock-de-v1" if provider_fn is mock_extract else "unknown")
    )
    last_error = "unknown error"
    error_feedback: str | None = None
    attempts_used = 0

    for attempt in range(1, max_retries + 2):
        attempts_used = attempt
        user_prompt = build_user_prompt(
            note["text"],
            error_feedback=error_feedback,
            output_lang=output_lang,
        )
        try:
            raw = provider_fn(note, SYSTEM_PROMPT, user_prompt)
            last_provider = raw.provider
            last_model = raw.model
            total_input_tokens += raw.input_tokens
            total_output_tokens += raw.output_tokens

            parsed = json.loads(strip_code_fence(raw.content))
            extraction = ClinicalExtraction.model_validate(parsed)

            issues = check_grounding(note["text"], extraction)
            if issues:
                last_error = "; ".join(issues)
                error_feedback = last_error
                continue

            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return NoteExtractionResult(
                id=note["id"],
                language=note["language"],
                extraction=extraction,
                metrics=NoteMetrics(
                    latency_ms=latency_ms,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    estimated_cost_usd=estimate_cost_usd(total_input_tokens, total_output_tokens, last_model),
                    attempts=attempt,
                    used_fallback=False,
                    provider=last_provider,
                    model=last_model,
                ),
            )
        except httpx.HTTPStatusError as exc:
            # Avoid embedding the raw router URL or host in saved extraction outputs.
            status = exc.response.status_code
            last_error = f"HTTP {status} from LLM provider"
            error_feedback = last_error
            if status in NON_RETRYABLE_STATUS:
                break
        except (json.JSONDecodeError, ValidationError, httpx.HTTPError, RuntimeError, KeyError, IndexError) as exc:
            last_error = str(exc)
            error_feedback = last_error

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return NoteExtractionResult(
        id=note["id"],
        language=note["language"],
        extraction=safe_fallback_extraction(last_error),
        metrics=NoteMetrics(
            latency_ms=latency_ms,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            estimated_cost_usd=estimate_cost_usd(total_input_tokens, total_output_tokens, last_model),
            attempts=attempts_used,
            used_fallback=True,
            provider=last_provider,
            model=last_model,
        ),
    )


def extract_batch(
    input_path: Path = Path("data/clinical_notes.json"),
    output_path: Path = Path("outputs/extractions.json"),
    provider_mode: str = "auto",
    max_retries: int = 2,
    output_lang: str = "de",
) -> list[NoteExtractionResult]:
    notes = json.loads(input_path.read_text(encoding="utf-8"))
    _, provider_fn = resolve_provider(provider_mode)
    results = [
        extract_note(note, provider_fn=provider_fn, max_retries=max_retries, output_lang=output_lang)
        for note in notes
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([item.model_dump() for item in results], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results
