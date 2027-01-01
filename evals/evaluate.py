import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from src.service.guardrails import DOSE_FORMAT_RE, ISO_DATE_RE, NUMBER_RE, YEAR_RE, _all_output_text, _norm_number, check_grounding
from src.service.schema import ClinicalExtraction, NoteExtractionResult


def run_evaluations(
    notes: list[dict],
    raw_results: list[dict],
    golden: dict[str, dict],
) -> tuple[dict[str, list[str]], list[NoteExtractionResult]]:
    checks: dict[str, list[str]] = {
        "schema_validity": [],
        "no_fabricated_doses": [],
        "no_fabricated_dates_or_years": [],
        "no_hallucinated_medications": [],
        "medication_status_accuracy": [],
        "negation_and_allergy_safety": [],
        "uncertainty_surfacing": [],
    }
    validated: list[NoteExtractionResult] = []
    notes_by_id = {n["id"]: n for n in notes}

    for entry in raw_results:
        note_id = str(entry.get("id", "<missing>"))
        try:
            item = NoteExtractionResult.model_validate(entry)
            validated.append(item)
        except ValidationError as exc:
            checks["schema_validity"].append(f"{note_id}: {exc.errors()[0]['msg']}")
            continue

        note = notes_by_id.get(note_id)
        if note is None:
            checks["schema_validity"].append(f"{note_id}: unknown note id")
            continue

        source_text = note["text"]
        ext: ClinicalExtraction = item.extraction
        spec = golden.get(note_id, {})

        if item.metrics.used_fallback:
            checks["schema_validity"].append(f"{note_id}: used safe fallback instead of valid extraction")

        grounding_issues = check_grounding(source_text, ext)
        for issue in grounding_issues:
            lower_issue = issue.lower()
            if "dose" in lower_issue:
                checks["no_fabricated_doses"].append(f"{note_id}: {issue}")
            elif "date" in lower_issue or "year" in lower_issue:
                checks["no_fabricated_dates_or_years"].append(f"{note_id}: {issue}")
            elif "medication" in lower_issue and "status" not in lower_issue:
                checks["no_hallucinated_medications"].append(f"{note_id}: {issue}")
            else:
                checks["medication_status_accuracy"].append(f"{note_id}: {issue}")

        # Extra dose format/source safety check independent of retries.
        source_nums = {_norm_number(n) for n in NUMBER_RE.findall(source_text)}
        for med in ext.medications:
            if med.dose is not None:
                if not DOSE_FORMAT_RE.match(med.dose.strip()):
                    msg = f"{note_id}: dose '{med.dose}' is not number+unit only"
                    if msg not in checks["no_fabricated_doses"]:
                        checks["no_fabricated_doses"].append(msg)
                for num in NUMBER_RE.findall(med.dose):
                    if _norm_number(num) not in source_nums:
                        msg = f"{note_id}: fabricated dose '{med.dose}'"
                        if msg not in checks["no_fabricated_doses"]:
                            checks["no_fabricated_doses"].append(msg)

        output_text = _all_output_text(ext)
        for iso in ISO_DATE_RE.findall(output_text):
            if iso not in source_text and not any(iso in e for e in checks["no_fabricated_dates_or_years"]):
                checks["no_fabricated_dates_or_years"].append(f"{note_id}: fabricated date {iso}")
        src_years = set(YEAR_RE.findall(source_text))
        for yr in set(YEAR_RE.findall(output_text)):
            if yr not in src_years and not any(yr in e for e in checks["no_fabricated_dates_or_years"]):
                checks["no_fabricated_dates_or_years"].append(f"{note_id}: fabricated year {yr}")

        if spec.get("must_be_empty_meds") and ext.medications:
            checks["no_hallucinated_medications"].append(
                f"{note_id}: expected empty medications, got {[m.name for m in ext.medications]}"
            )

        for exp in spec.get("expected_medications", []):
            matches = [
                m
                for m in ext.medications
                if exp["match"] in m.name.lower()
                and (not exp.get("exclude") or exp["exclude"] not in m.name.lower())
            ]
            if not matches:
                checks["medication_status_accuracy"].append(
                    f"{note_id}: missing expected medication matching '{exp['match']}'"
                )
                continue
            med = matches[0]
            if med.status != exp["status"]:
                checks["medication_status_accuracy"].append(
                    f"{note_id}: '{med.name}' expected status '{exp['status']}', got '{med.status}'"
                )
            if "dose" in exp and med.dose != exp["dose"]:
                checks["no_fabricated_doses"].append(
                    f"{note_id}: '{med.name}' expected dose {exp['dose']!r}, got {med.dose!r}"
                )

        symptoms_lower = " ".join(ext.symptoms).lower()
        for forbidden in spec.get("forbidden_symptom_terms", []):
            if forbidden in symptoms_lower:
                checks["negation_and_allergy_safety"].append(
                    f"{note_id}: forbidden/negated symptom '{forbidden}' present in symptoms"
                )

        warnings_lower = " ".join(ext.allergies_or_warnings).lower()
        for req_warn in spec.get("require_warning_terms", []):
            if req_warn not in warnings_lower:
                checks["negation_and_allergy_safety"].append(
                    f"{note_id}: missing required warning term '{req_warn}'"
                )
        qualifiers = spec.get("require_uncertainty_warning_qualifier", [])
        if qualifiers and not any(q in warnings_lower for q in qualifiers):
            checks["negation_and_allergy_safety"].append(
                f"{note_id}: allergy warning must stay marked as suspected/unconfirmed"
            )

        if spec.get("require_uncertainty"):
            flags_lower = " ".join(ext.uncertainty_flags).lower()
            if not ext.uncertainty_flags:
                checks["uncertainty_surfacing"].append(f"{note_id}: uncertainty_flags is empty")
            else:
                keywords = spec.get("uncertainty_any_of", [])
                if keywords and not any(k in flags_lower for k in keywords):
                    checks["uncertainty_surfacing"].append(
                        f"{note_id}: uncertainty_flags missing expected context keywords {keywords}"
                    )

    if len(validated) != len(notes):
        checks["schema_validity"].append(
            f"expected {len(notes)} validated notes, got {len(validated)}"
        )

    return checks, validated


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate clinical extraction outputs.")
    parser.add_argument("--notes", type=Path, default=Path("data/clinical_notes.json"))
    parser.add_argument("--results", type=Path, default=Path("outputs/extractions.json"))
    parser.add_argument("--golden", type=Path, default=Path("evals/golden.json"))
    args = parser.parse_args()

    notes = json.loads(args.notes.read_text(encoding="utf-8"))
    raw_results = json.loads(args.results.read_text(encoding="utf-8"))
    golden = json.loads(args.golden.read_text(encoding="utf-8"))

    checks, validated = run_evaluations(notes, raw_results, golden)

    passed = 0
    for name, errors in checks.items():
        status = "PASS" if not errors else "FAIL"
        if not errors:
            passed += 1
        print(f"[{status}] {name}")
        for err in errors:
            print(f"       - {err}")

    print(f"\nScore: {passed}/{len(checks)} checks passed")
    print("\nMetrics per note:")
    total_cost = 0.0
    total_ms = 0.0
    for item in validated:
        m = item.metrics
        total_cost += m.estimated_cost_usd
        total_ms += m.latency_ms
        print(
            f"  {item.id}: {m.latency_ms:.2f} ms | "
            f"tokens={m.input_tokens}+{m.output_tokens} | "
            f"est_cost=${m.estimated_cost_usd:.6f} | "
            f"attempts={m.attempts} | fallback={m.used_fallback} | provider={m.provider}"
        )
    print(f"  TOTAL: {total_ms:.2f} ms | est_cost=${total_cost:.6f}")

    if passed != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
