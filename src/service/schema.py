from typing import Literal

from pydantic import BaseModel, ConfigDict

MedicationStatus = Literal["active", "stopped", "prescribed", "uncertain"]


class Medication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    dose: str | None
    status: MedicationStatus


class ClinicalExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    symptoms: list[str]
    medications: list[Medication]
    allergies_or_warnings: list[str]
    follow_up_actions: list[str]
    uncertainty_flags: list[str]


class NoteMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    attempts: int
    used_fallback: bool
    provider: str
    model: str


class NoteExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    language: str
    extraction: ClinicalExtraction
    metrics: NoteMetrics


def safe_fallback_extraction(reason: str) -> ClinicalExtraction:
    return ClinicalExtraction(
        symptoms=[],
        medications=[],
        allergies_or_warnings=[],
        follow_up_actions=[],
        uncertainty_flags=[
            f"Automated extraction failed ({reason}). Manual physician verification required."
        ],
    )
