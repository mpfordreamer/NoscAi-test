from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Query
from pydantic import BaseModel

from src.service.extractor import extract_batch, extract_note, resolve_provider
from src.service.schema import NoteExtractionResult

load_dotenv()

app = FastAPI(title="ClinicOS Clinical Note Extractor")


class ExtractRequest(BaseModel):
    id: str = "note_custom"
    language: str = "de"
    text: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract", response_model=NoteExtractionResult)
def extract_single(
    payload: ExtractRequest,
    provider: Literal["auto", "live", "mock"] = "auto",
    max_retries: int = Query(default=2, ge=0, le=3),
    output_lang: Literal["de", "en"] = "de",
) -> NoteExtractionResult:
    _, provider_fn = resolve_provider(provider)
    return extract_note(
        payload.model_dump(),
        provider_fn=provider_fn,
        max_retries=max_retries,
        output_lang=output_lang,
    )


@app.post("/extract/batch", response_model=list[NoteExtractionResult])
def extract_all(
    provider: Literal["auto", "live", "mock"] = "auto",
    max_retries: int = Query(default=2, ge=0, le=3),
    output_lang: Literal["de", "en"] = "de",
) -> list[NoteExtractionResult]:
    return extract_batch(
        provider_mode=provider,
        max_retries=max_retries,
        output_lang=output_lang,
    )
