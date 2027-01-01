# AI Engineer: Practical Exercise (ClinicOS / NoscAi)

- **Timebox:** 60 to 90 minutes (judgment over polish)
- **AI Policy:** AI coding tools are allowed; follow-up call walks through the code line by line with a small live change.
- **Data Notice:** All notes in [`data/clinical_notes.json`](./data/clinical_notes.json) are 100% synthetic.

## Quick Setup (2 Commands)

```powershell
pip install -r requirements.txt
uvicorn src.router:app --reload --port 8001
```

Open Swagger UI at `http://127.0.0.1:8001/docs` (port `8001` avoids `WinError 10013` when Windows reserves port `8000`).

Endpoints:
- `GET /health` returns `{"status": "ok"}`
- `POST /extract?provider=auto|live|mock&output_lang=de|en` extracts one clinical note JSON payload
- `POST /extract/batch?provider=auto|live|mock&output_lang=de|en` runs all 5 notes in `data/clinical_notes.json` and updates `outputs/extractions.json`

`output_lang=en` instructs the live LLM to write descriptive fields in English while keeping medication names, doses, and source terms exact (`mock` stays German-only to avoid duplicating fixtures). Without a `.env` file, `provider=auto` falls back cleanly to `mock` so anyone can test locally offline.

To use a live OpenAI-compatible LLM endpoint:

```powershell
Copy-Item .env.example .env
# Fill NINE_ROUTER_BASE_URL, NINE_ROUTER_API_KEY, and NINE_ROUTER_MODEL in .env
uvicorn src.router:app --reload --port 8001
```

Run automated evaluation and unit tests (offline, zero API cost):

```powershell
python -m evals.evaluate
python -m pytest -v
```

## Output Schema

Each note in `outputs/extractions.json` follows strict Pydantic v2 validation (`extra="forbid"`, `strict=True`):

- `symptoms`: `string[]`
- `medications`: `Array<{ name: string, dose: string | null, status: "active" | "stopped" | "prescribed" | "uncertain" }>`
- `allergies_or_warnings`: `string[]`
- `follow_up_actions`: `string[]`
- `uncertainty_flags`: `string[]`
- `metrics`: `latency_ms`, `input_tokens`, `output_tokens`, `estimated_cost_usd`, `attempts`, `used_fallback`, `provider`, `model`

Dose values are stored strictly as **number + unit only** (for example `"400mg"`, `"5mg"`, `"12.5mg"`, `"3g"`), or `null` when uncertain or questioned (as in `note_05`).

## Project Structure (Router to Service)

```text
ai-engineer/
  data/clinical_notes.json     Synthetic German input notes (unchanged)
  src/
    router.py                  FastAPI HTTP endpoints only (/health, /extract, /extract/batch)
    service/
      extractor.py             Prompt -> provider -> Pydantic -> guardrails -> retry/fallback + extract_batch
      providers.py             Two plain functions: live_extract (httpx) and mock_extract (offline baseline)
      schema.py                Strict Pydantic v2 models + safe_fallback_extraction
      prompts.py               Versioned German clinical extraction prompt + retry feedback builder
      guardrails.py            Deterministic checks for dose format, source anchoring, truncated drugs, and dates
  evals/
    golden.json                Hand-audited expectations for note_01 through note_05
    evaluate.py                7 automated checks + per-note latency and estimated token cost report
  tests/
    test_pipeline.py           13 offline unit tests (schema, guardrails, retry, fallback, DeepSeek <think>, stream=false, output_lang, FastAPI)
  outputs/extractions.json     Tracked live extraction snapshot (deepseek-flash, 7/7 evals passing)
```

Common live-change entry points:
- Add or change an output field: `src/service/schema.py` -> `src/service/prompts.py`
- Add a clinical safety rule: `src/service/guardrails.py`
- Adjust retry count, fallback behavior, or cost rates: `src/service/extractor.py`
- Add an automated eval check: `evals/golden.json` and `evals/evaluate.py`

## Decision Log

1. Built the strict Pydantic schema (`src/service/schema.py`), German extraction prompt (`src/service/prompts.py`), and deterministic guardrails (`src/service/guardrails.py`) first, then kept `src/router.py` as thin FastAPI endpoints only calling `src/service/extractor.py` so every file stays short and easy to edit live.
2. Biggest tradeoff: kept dose values strictly numeric + unit (`"400mg"`, `"5mg"`) and skipped Docker, databases, and orchestration frameworks, favoring a thin FastAPI endpoint layer over a decoupled service for clarity and live-editability.
3. Added deterministic checks on top of prompt instructions (dose format/grounding, `?` doses forced to `null`/`uncertain`, no expanding `Metf...` into confirmed `Metformin`, no invented years/ISO dates) so safety does not rely solely on LLM compliance.
4. Hit two real integration bugs against `NINE_ROUTER_*` (`priority-model` combo): first an upstream `gemini/gemini-3.5-flash-lite` `429`/`503` quota error, then `JSONDecodeError` because the router streamed `text/event-stream` unless `"stream": False` was sent. Added fail-fast handling (`401/403/429/503`), sanitized HTTP errors, `<think>` stripping, `"stream": False`, and a `content-type` guard; live `deepseek-flash` then passed `7/7` evals on attempt 1 (`14.70s` total, `$0.011919` est., ~2.9k router-injected prompt tokens per call).
5. Where AI tools helped and fell short: fast scaffolding of Pydantic models and negative pytest cases, while real edge cases (sanitizing raw router URLs from fallback errors, fail-fast HTTP status handling, diagnosing SSE streaming responses, avoiding over-abstracted `Protocol` classes, and splitting `/` drug combos in guardrails) required manual judgment.
6. With one more day: measure prompt versions across a larger synthetic set, add per-field `evidence_span` citations, expose exact router billing rates, and wire CI to run `pytest` and `evaluate.py` on every pull request.

## Notes on Sample Output

`outputs/extractions.json` contains a real live extraction run from `deepseek-flash` via `NINE_ROUTER_*`: all 5 notes succeeded on attempt 1 (`used_fallback: false`), total latency `14,702.92 ms`, total estimated cost `$0.011919` (using placeholder `$0.50/$1.50` per 1M tokens; note the router proxy prepends ~2,900 prompt tokens per call), passing `7/7` checks in `evals/evaluate.py`.
