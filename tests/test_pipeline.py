import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from evals.evaluate import run_evaluations
from src.router import app
from src.service.extractor import extract_note
from src.service.guardrails import check_grounding
from src.service.prompts import build_user_prompt
from src.service.providers import RawResponse, live_extract, mock_extract
from src.service.schema import ClinicalExtraction

ROOT = Path(__file__).resolve().parent.parent
NOTES = json.loads((ROOT / "data" / "clinical_notes.json").read_text(encoding="utf-8"))
GOLDEN = json.loads((ROOT / "evals" / "golden.json").read_text(encoding="utf-8"))


def test_schema_rejects_extra_keys_and_invalid_status() -> None:
    with pytest.raises(ValidationError):
        ClinicalExtraction.model_validate(
            {
                "symptoms": [],
                "medications": [],
                "allergies_or_warnings": [],
                "follow_up_actions": [],
                "uncertainty_flags": [],
                "extra_field": "nope",
            }
        )

    with pytest.raises(ValidationError):
        ClinicalExtraction.model_validate(
            {
                "symptoms": [],
                "medications": [{"name": "Ibuprofen", "dose": "400mg", "status": "maybe"}],
                "allergies_or_warnings": [],
                "follow_up_actions": [],
                "uncertainty_flags": [],
            }
        )


def test_guardrails_catch_fabricated_dose_format_and_year() -> None:
    note_01 = NOTES[0]["text"]
    bad_ext = ClinicalExtraction(
        symptoms=["Reizhusten"],
        medications=[{"name": "Ibuprofen", "dose": "800mg b. Bed.", "status": "active"}],
        allergies_or_warnings=[],
        follow_up_actions=["Wiedervorstellung am 2027-01-05"],
        uncertainty_flags=[],
    )
    issues = check_grounding(note_01, bad_ext)
    joined = " ".join(issues).lower()
    assert "number + unit" in joined
    assert "800" in joined
    assert "2027-01-05" in joined


def test_guardrails_catch_expanded_truncated_drug_and_questioned_dose() -> None:
    note_05 = NOTES[4]["text"]
    bad_ext = ClinicalExtraction(
        symptoms=[],
        medications=[{"name": "Metformin", "dose": "1000mg", "status": "active"}],
        allergies_or_warnings=[],
        follow_up_actions=[],
        uncertainty_flags=[],
    )
    issues = check_grounding(note_05, bad_ext)
    joined = " ".join(issues).lower()
    assert "expands truncated" in joined
    assert "must be null" in joined
    assert "status 'uncertain'" in joined


def test_extract_note_retries_then_succeeds() -> None:
    calls = 0

    def flaky_provider(note: dict, system_prompt: str, user_prompt: str) -> RawResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return RawResponse(
                content="{not valid json",
                input_tokens=10,
                output_tokens=5,
                model="test-model",
                provider="test",
            )
        return mock_extract(note, system_prompt, user_prompt)

    result = extract_note(NOTES[0], provider_fn=flaky_provider, max_retries=2)
    assert calls == 2
    assert result.metrics.attempts == 2
    assert result.metrics.used_fallback is False
    assert result.extraction.medications[0].dose == "400mg"


def test_extract_note_uses_safe_fallback_after_max_retries() -> None:
    def broken_provider(note: dict, system_prompt: str, user_prompt: str) -> RawResponse:
        return RawResponse(
            content='{"symptoms": ["wrong"]}',
            input_tokens=10,
            output_tokens=5,
            model="test-model",
            provider="test",
        )

    result = extract_note(NOTES[2], provider_fn=broken_provider, max_retries=2)
    assert result.metrics.attempts == 3
    assert result.metrics.used_fallback is True
    assert result.extraction.medications == []
    assert result.extraction.uncertainty_flags


def test_evals_fail_on_negated_symptom_and_unqualified_allergy() -> None:
    raw_results = [extract_note(n, provider_fn=mock_extract).model_dump() for n in NOTES]
    raw_results[0]["extraction"]["symptoms"].append("Fieber")
    raw_results[3]["extraction"]["allergies_or_warnings"] = ["Penicillinallergie"]

    checks, _ = run_evaluations(NOTES, raw_results, GOLDEN)
    assert checks["negation_and_allergy_safety"]
    assert any("note_01" in msg for msg in checks["negation_and_allergy_safety"])
    assert any("note_04" in msg for msg in checks["negation_and_allergy_safety"])


def test_health_endpoint() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_extract_endpoint_mock() -> None:
    client = TestClient(app)
    response = client.post("/extract?provider=mock", json=NOTES[0])
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == "note_01"
    assert body["extraction"]["medications"][0]["dose"] == "400mg"
    assert body["metrics"]["used_fallback"] is False


def test_extract_note_strips_deepseek_think_block() -> None:
    def thinking_provider(note: dict, system_prompt: str, user_prompt: str) -> RawResponse:
        mock_json = mock_extract(note, system_prompt, user_prompt).content
        return RawResponse(
            content=f"<think>Check negation: kein Fieber.</think>\n```json\n{mock_json}\n```",
            input_tokens=20,
            output_tokens=15,
            model="priority-model",
            provider="live",
        )

    result = extract_note(NOTES[0], provider_fn=thinking_provider, max_retries=2)
    assert result.metrics.attempts == 1
    assert result.metrics.used_fallback is False
    assert result.extraction.medications[0].dose == "400mg"


def test_extract_note_fails_fast_on_503() -> None:
    calls = 0

    def unavailable_provider(note: dict, system_prompt: str, user_prompt: str) -> RawResponse:
        nonlocal calls
        calls += 1
        request = httpx.Request("POST", "http://private-router.local/v1/chat/completions")
        response = httpx.Response(503, request=request)
        raise httpx.HTTPStatusError("Service Unavailable", request=request, response=response)

    result = extract_note(NOTES[4], provider_fn=unavailable_provider, max_retries=2)
    assert calls == 1
    assert result.metrics.attempts == 1
    assert result.metrics.used_fallback is True
    flag = result.extraction.uncertainty_flags[0]
    assert "HTTP 503" in flag
    assert "private-router.local" not in flag


def test_live_extract_sets_stream_false(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_post(url: str, headers: dict, json: dict, timeout: float) -> httpx.Response:
        captured["payload"] = json
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "application/json"},
            json={
                "model": "deepseek-flash",
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 12},
            },
        )

    monkeypatch.setenv("NINE_ROUTER_BASE_URL", "http://example-router.local/v1")
    monkeypatch.setenv("NINE_ROUTER_API_KEY", "test-key")
    monkeypatch.setenv("NINE_ROUTER_MODEL", "priority-model")
    monkeypatch.setattr(httpx, "post", fake_post)

    raw = live_extract(NOTES[0], "sys", "usr")
    assert captured["payload"]["stream"] is False
    assert raw.model == "deepseek-flash"
    assert raw.input_tokens == 120
    assert raw.output_tokens == 12


def test_build_user_prompt_english_mode() -> None:
    default_prompt = build_user_prompt("Test note")
    en_prompt = build_user_prompt("Test note", output_lang="en")
    assert "clear English" not in default_prompt
    assert "clear English" in en_prompt


def test_extract_rejects_excessive_retries() -> None:
    client = TestClient(app)
    response = client.post("/extract?provider=mock&max_retries=100", json=NOTES[0])
    assert response.status_code == 422
