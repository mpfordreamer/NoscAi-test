PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You extract structured clinical data from short German clinical notes.
Return ONLY valid JSON matching this exact schema (no extra keys, no markdown):
{
  "symptoms": ["string"],
  "medications": [
    {
      "name": "string",
      "dose": "string or null",
      "status": "active" | "stopped" | "prescribed" | "uncertain"
    }
  ],
  "allergies_or_warnings": ["string"],
  "follow_up_actions": ["string"],
  "uncertainty_flags": ["string"]
}

Strict clinical safety rules:
1. Keep wording faithful to the German source note. Do not invent diagnoses, unstated symptoms, calendar dates, or years.
2. Negation: "kein Fieber" or unremarkable findings ("o.B.") are NOT symptoms.
3. Medication dose format: number + unit ONLY (e.g. "400mg", "5mg", "12.5mg", "3g"). Exclude schedules like "b. Bed.", "1-0-0", or "Einmalgabe".
4. If a dose is questioned (e.g. "1000?"), illegible, or missing, set "dose": null and "status": "uncertain".
5. If a drug name is truncated (e.g. "Metf..."), keep "Metf..." as "name" and do NOT silently expand it to a full drug name. Mention the suspected expansion only inside "uncertainty_flags" for doctor verification.
6. Medication status rules:
   - "active": currently taken regularly or as needed ("b. Bed.", "regelmaessig eingenommen").
   - "stopped": discontinued ("abgesetzt").
   - "prescribed": newly prescribed ("Rezept").
   - "uncertain": only discussed ("besprochen"), illegible, incomplete, or unconfirmed.
7. Relative dates ("letzte Woche", "kommenden Dienstag") and yearless dates ("14.05.") must NEVER be converted to full dates or years. Flag them in "uncertainty_flags" when exact timing needs verification.
8. Suspected allergies ("V.a. Penicillinallergie", "nicht gesichert") go in "allergies_or_warnings" marked as suspected/unconfirmed AND in "uncertainty_flags".
9. Second-hand phone reports, missing hospital discharge letters ("Brief liegt noch nicht vor"), and incomplete medication lists must be flagged in "uncertainty_flags".
10. When a note lists multiple drugs or a combination discussed as a switch (e.g. "Umstellung auf Ramipril 5mg + HCT 12.5mg besprochen"), list the discussed regimen with status "uncertain" (keep Ramipril active and Amlodipin stopped separately) and flag that the switch is not yet confirmed as prescribed.
11. Include adverse reactions (e.g. "Knochelodem" from Amlodipin) and critical contrast-CT pause warnings (e.g. "Pause vor KM-CT") in "allergies_or_warnings".
"""


def build_user_prompt(
    note_text: str,
    error_feedback: str | None = None,
    output_lang: str = "de",
) -> str:
    prompt = f"Clinical note (de):\n{note_text}"
    if output_lang == "en":
        prompt += (
            "\n\nWrite descriptive fields (symptoms, allergies_or_warnings, follow_up_actions, "
            "uncertainty_flags) in clear English. Keep medication names, number+unit doses, and "
            "source terms like 'Metf...' or '14.05.' exact as written in the note."
        )
    if error_feedback:
        prompt += (
            "\n\nYour previous JSON failed validation. Fix these exact issues and return ONLY valid JSON:\n"
            f"{error_feedback}"
        )
    return prompt
