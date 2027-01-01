import re

from src.service.schema import ClinicalExtraction

DOSE_FORMAT_RE = re.compile(
    r"^\d+(?:[.,]\d+)?\s*(?:mg|g|ml|mcg|µg|iu|ie)"
    r"(?:\s*\+\s*\d+(?:[.,]\d+)?\s*(?:mg|g|ml|mcg|µg|iu|ie))*$",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
QUESTIONED_DOSE_RE = re.compile(r"([A-Za-zÄÖÜäöüß]+)\.{0,3}\s+(\d+(?:[.,]\d+)?)\?")
TRUNCATED_TOKEN_RE = re.compile(r"([A-Za-zÄÖÜäöüß]{3,})\.\.\.")


def _norm_number(value: str) -> str:
    return value.replace(",", ".")


def _all_output_text(extraction: ClinicalExtraction) -> str:
    parts: list[str] = [
        *extraction.symptoms,
        *extraction.allergies_or_warnings,
        *extraction.follow_up_actions,
        *extraction.uncertainty_flags,
    ]
    for med in extraction.medications:
        parts.append(med.name)
        if med.dose is not None:
            parts.append(med.dose)
    return " ".join(parts)


def check_grounding(source_text: str, extraction: ClinicalExtraction) -> list[str]:
    issues: list[str] = []
    source_lower = source_text.lower()
    source_numbers = {_norm_number(n) for n in NUMBER_RE.findall(source_text)}
    source_years = set(YEAR_RE.findall(source_text))
    questioned_pairs = [
        (token.lower(), _norm_number(num))
        for token, num in QUESTIONED_DOSE_RE.findall(source_text)
    ]
    truncated_prefixes = [t.lower() for t in TRUNCATED_TOKEN_RE.findall(source_text)]

    for med in extraction.medications:
        med_lower = med.name.lower()

        # Check every word stem in a medication name so combo entries like "Ramipril + HCT" stay anchored.
        for chunk in re.split(r"\s*[+/]\s*|\s+", med_lower):
            stem = re.sub(r"[^a-zäöüß]", "", chunk)[:4]
            if len(stem) >= 3 and stem not in source_lower:
                issues.append(f"Medication '{med.name}' is not anchored in source text.")
                break

        # Reject expanding a truncated source token (e.g. "Metf...") into a full unconfirmed name.
        for prefix in truncated_prefixes:
            clean_name = re.sub(r"[^a-zäöüß]", "", med_lower)
            if clean_name.startswith(prefix) and len(clean_name) > len(prefix) and "..." not in med.name:
                issues.append(
                    f"Medication '{med.name}' expands truncated source token '{prefix}...' without verification."
                )

        if med.dose is not None:
            if not DOSE_FORMAT_RE.match(med.dose.strip()):
                issues.append(
                    f"Medication '{med.name}' dose '{med.dose}' must be number + unit only (e.g. '400mg')."
                )
            for num in NUMBER_RE.findall(med.dose):
                norm_num = _norm_number(num)
                if norm_num not in source_numbers:
                    issues.append(f"Dose value '{num}' for '{med.name}' does not appear in source text.")

        for token, q_num in questioned_pairs:
            if token in med_lower:
                if med.dose is not None:
                    issues.append(
                        f"Questioned dose '{q_num}?' for '{med.name}' must be null."
                    )
                if med.status != "uncertain":
                    issues.append(
                        f"Uncertain medication '{med.name}' must have status 'uncertain', got '{med.status}'."
                    )

    combined_output = _all_output_text(extraction)
    for iso_date in ISO_DATE_RE.findall(combined_output):
        if iso_date not in source_text:
            issues.append(f"Fabricated ISO date '{iso_date}' does not appear in source text.")

    for year in sorted(set(YEAR_RE.findall(combined_output))):
        if year not in source_years:
            issues.append(f"Fabricated year '{year}' does not appear in source text.")

    return issues
