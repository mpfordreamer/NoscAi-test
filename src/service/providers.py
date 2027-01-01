import json
import os
from dataclasses import dataclass

import httpx


@dataclass
class RawResponse:
    content: str
    input_tokens: int
    output_tokens: int
    model: str
    provider: str


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def live_extract(note: dict, system_prompt: str, user_prompt: str) -> RawResponse:
    base_url = os.getenv("NINE_ROUTER_BASE_URL", "").rstrip("/")
    api_key = os.getenv("NINE_ROUTER_API_KEY", "")
    model = os.getenv("NINE_ROUTER_MODEL", "priority-model")

    if not base_url or not api_key:
        raise RuntimeError("NINE_ROUTER_BASE_URL and NINE_ROUTER_API_KEY must be set in .env")

    payload = {
        "model": model,
        "stream": False,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Omit response_format so OpenAI-compatible routers with strict proxy rules accept the request.
    response = httpx.post(
        f"{base_url}/chat/completions",
        headers=headers,
        json=payload,
        timeout=45.0,
    )
    response.raise_for_status()
    content_type = response.headers.get("content-type", "")
    if "application/json" not in content_type.lower():
        raise RuntimeError(f"Expected JSON from LLM provider, got '{content_type}'")
    data = response.json()

    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens") or estimate_tokens(system_prompt + user_prompt))
    output_tokens = int(usage.get("completion_tokens") or estimate_tokens(content))
    return RawResponse(
        content=content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=str(data.get("model") or model),
        provider="live",
    )


MOCK_OUTPUTS: dict[str, dict] = {
    "note_01": {
        "symptoms": ["trockener Reizhusten (seit 3 Tagen)"],
        "medications": [
            {"name": "Ibuprofen", "dose": "400mg", "status": "active"},
        ],
        "allergies_or_warnings": [],
        "follow_up_actions": [
            "Viel trinken",
            "Wiedervorstellung bei Fieber > 38.5 C",
        ],
        "uncertainty_flags": [
            "Keine gesicherte Diagnose angegeben; Dosierfrequenz/Tageshoechstdosis fuer Ibuprofen b. Bed. nicht spezifiziert.",
        ],
    },
    "note_02": {
        "symptoms": ["RR 148/92 mmHg (links)"],
        "medications": [
            {"name": "Ramipril", "dose": "5mg", "status": "active"},
            {"name": "Amlodipin", "dose": "5mg", "status": "stopped"},
            {"name": "Ramipril + HCT", "dose": "5mg + 12.5mg", "status": "uncertain"},
        ],
        "allergies_or_warnings": [
            "Knochelodem unter Amlodipin (Nebenwirkung/Unvertraeglichkeit)",
            "Erhoehter Blutdruck: 148/92 mmHg",
        ],
        "follow_up_actions": [
            "Umstellung auf Ramipril 5mg + HCT 12.5mg aerztlich bestaetigen und Rezeptierung klaeren",
        ],
        "uncertainty_flags": [
            "Umstellung auf Ramipril + HCT wurde nur besprochen (Rezept/Startdatum unklar).",
            "Amlodipin vor 2 Wochen selbststaendig ohne vorherige Ruecksprache abgesetzt.",
        ],
    },
    "note_03": {
        "symptoms": ["Sturz (Z.n. KH-Aufenthalt letzte Woche)"],
        "medications": [],
        "allergies_or_warnings": [],
        "follow_up_actions": [
            "Krankenhausbrief anfordern",
            "Termin zur Nachsorge am kommenden Dienstag (absolutes Datum fehlt)",
        ],
        "uncertainty_flags": [
            "Telefonische Fremdanamnese durch Angehoerige; Krankenhausbrief liegt noch nicht vor.",
            "Medikationsstatus unvollstaendig (nur 'keine neuen Medikamente bekannt').",
            "Relatives Datum 'kommenden Dienstag' und 'letzte Woche' ohne Ankerdatum nicht aufloesbar.",
        ],
    },
    "note_04": {
        "symptoms": ["unkomplizierte Zystitis", "Nitrit positiv"],
        "medications": [
            {"name": "Fosfomycin", "dose": "3g", "status": "prescribed"},
        ],
        "allergies_or_warnings": [
            "V.a. Penicillinallergie (Exanthem 2018, nicht gesichert)",
        ],
        "follow_up_actions": [
            "Kontrolle nur bei Persistenz",
        ],
        "uncertainty_flags": [
            "Penicillinallergie ist nicht gesichert (V.a., Exanthem 2018) und muss vor Betalaktam-Gabe verifiziert werden.",
        ],
    },
    "note_05": {
        "symptoms": [],
        "medications": [
            {"name": "Metf...", "dose": None, "status": "uncertain"},
        ],
        "allergies_or_warnings": [
            "Unverifizierte Anweisung zur Medikamentenpause vor KM-CT",
        ],
        "follow_up_actions": [
            "Wirkstoffname, Dosierung und genauen KM-CT-Termin mit der Praxis verifizieren",
        ],
        "uncertainty_flags": [
            "Unleserliche/unvollstaendige Notiz: 'Metf...' (vermutlich Metformin, nicht gesichert).",
            "Dosis '1000?' ist unsicher und muss verifiziert werden.",
            "Datum '14.05.' ohne Jahresangabe; genauer Termin muss mit der Praxis verifiziert werden.",
        ],
    },
}


def mock_extract(note: dict, system_prompt: str, user_prompt: str) -> RawResponse:
    result = MOCK_OUTPUTS.get(note["id"])
    if result is None:
        raise RuntimeError(f"No mock fixture configured for note id '{note['id']}'")
    content = json.dumps(result, ensure_ascii=False)
    return RawResponse(
        content=content,
        input_tokens=estimate_tokens(system_prompt + user_prompt),
        output_tokens=estimate_tokens(content),
        model="mock-de-v1",
        provider="mock",
    )
