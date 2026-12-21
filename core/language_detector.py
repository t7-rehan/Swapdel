"""Automatic language detection for English, Hindi, and Marathi with unsupported-language guard."""

import re
from dataclasses import dataclass

from config.settings import SUPPORTED_LANGUAGES


class UnsupportedLanguageError(ValueError):
    """Raised when a customer ticket is in an unsupported language."""


@dataclass(frozen=True)
class LanguageDetectionResult:
    """Detected language metadata for a customer message."""

    language_code: str
    language_name: str
    is_supported: bool
    method: str
    note: str


_MARATHI_WORDS = {
    "आहे", "आहेत", "नाही", "मला", "माझा", "माझी", "माझे", "माझ्या",
    "तुम्ही", "तुमचे", "तुमच्या", "तुम्हाला", "मिळाले", "मिळाली", "आले",
    "आलेली", "येत", "येतो", "झाले", "झालेले", "करता", "करा", "करू",
    "शकत", "कधी", "का", "अजून", "दोनदा", "कापले", "गेले", "परतावा",
    "माहिती", "द्याल", "सांगा", "तपासा", "वापरता", "होत", "तरी",
    "बद्दल", "साठी", "उघडताना", "खात्यात", "मदतीबद्दल", "जलद",
}

_HINDI_WORDS = {
    "है", "हैं", "हूँ", "नहीं", "मुझे", "मेरा", "मेरी", "मेरे", "आप",
    "आपका", "आपकी", "आपके", "मिला", "मिली", "आया", "रहा", "रही",
    "रहे", "हुआ", "हुई", "गया", "गई", "गए", "किया", "करें", "कर",
    "पा", "सकता", "कब", "क्यों", "अभी", "तक", "दो", "बार", "काट",
    "लिए", "चाहिए", "बताएं", "कृपया", "खाते", "पहुंचा", "चुकी",
    "जबकि", "खोलता", "जाता", "धन्यवाद", "सेवा", "जांच",
}

_MARATHI_SUFFIXES = ("च्या", "ची", "चे", "तून", "बद्दल", "साठी", "मध्ये", "ला", "ना")

_NON_ENGLISH_LATIN_MARKERS = {
    "hola", "gracias", "por", "para", "quiero", "tengo", "donde", "esta", "pedido", "ayuda",
    "bonjour", "merci", "mon", "commande", "pourquoi", "avec", "est", "pas", "suis",
    "hallo", "danke", "bitte", "meine", "bestellung", "nicht", "warum", "ich",
    "obrigado", "olá", "meu", "não", "está", "como", "preciso",
}

_ENGLISH_MARKERS = {
    "the", "is", "are", "was", "were", "my", "i", "not", "and", "for", "to", "have",
    "has", "with", "can", "you", "your", "this", "that", "please", "help", "order",
    "payment", "refund", "account", "login", "password", "package", "delivery", "app",
    "error", "thank", "hi", "hello", "what", "when", "where", "how",
}

_OTHER_SCRIPTS = [
    (0x0600, 0x06FF, "Arabic script"),
    (0x0400, 0x04FF, "Cyrillic script"),
    (0x0980, 0x09FF, "Bengali script"),
    (0x0A00, 0x0A7F, "Gurmukhi (Punjabi) script"),
    (0x0A80, 0x0AFF, "Gujarati script"),
    (0x0B80, 0x0BFF, "Tamil script"),
    (0x0C00, 0x0C7F, "Telugu script"),
    (0x0C80, 0x0CFF, "Kannada script"),
    (0x0D00, 0x0D7F, "Malayalam script"),
    (0x4E00, 0x9FFF, "CJK (Chinese/Japanese/Korean) script"),
    (0x3040, 0x30FF, "Japanese Kana script"),
    (0xAC00, 0xD7AF, "Korean Hangul script"),
]


def _detect_script_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {"devanagari": 0, "latin": 0, "other": 0}
    other_names: dict[str, int] = {}
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            counts["devanagari"] += 1
        elif ("a" <= ch.lower() <= "z") or (0x00C0 <= cp <= 0x024F):
            counts["latin"] += 1
        else:
            counts["other"] += 1
            matched = "Non-supported Unicode script"
            for start, end, name in _OTHER_SCRIPTS:
                if start <= cp <= end:
                    matched = name
                    break
            other_names[matched] = other_names.get(matched, 0) + 1
    counts["_top_other"] = max(other_names, key=other_names.get) if other_names else ""  # type: ignore[assignment]
    return counts


def detect_language(text: str) -> LanguageDetectionResult:
    """Detect English (en), Hindi (hi), Marathi (mr), or unsupported language cleanly."""
    cleaned = text.strip() if isinstance(text, str) else ""
    if not cleaned:
        return LanguageDetectionResult(
            language_code="unsupported",
            language_name="Unknown",
            is_supported=False,
            method="empty-check",
            note="Empty text cannot be detected.",
        )

    counts = _detect_script_counts(cleaned)
    dev = counts["devanagari"]
    lat = counts["latin"]
    oth = counts["other"]

    if oth > max(dev, lat):
        script_name = str(counts.get("_top_other") or "Unsupported script")
        return LanguageDetectionResult(
            language_code="unsupported",
            language_name=f"Unsupported ({script_name})",
            is_supported=False,
            method="unicode-script",
            note=(
                f"Detected {script_name}. Swapdel currently supports English, Hindi, and Marathi only; "
                "refusing unreliable predictions."
            ),
        )

    if dev > 0 and dev >= lat:
        tokens = re.findall(r"[\u0900-\u097F]+", cleaned)
        mr_score = 3 if "\u0933" in cleaned else 0  # 'ळ' is strongly Marathi
        hi_score = 0
        for tok in tokens:
            if tok in _MARATHI_WORDS:
                mr_score += 2
            if tok in _HINDI_WORDS:
                hi_score += 2
            if any(tok.endswith(suf) and len(tok) > len(suf) + 1 for suf in _MARATHI_SUFFIXES):
                mr_score += 1

        # Marathi uses 'मी' / 'आहे' vs Hindi 'मैं' / 'हूँ' / 'है'
        if mr_score > hi_score:
            return LanguageDetectionResult(
                language_code="mr",
                language_name=SUPPORTED_LANGUAGES["mr"],
                is_supported=True,
                method="devanagari-lexical",
                note="Detected Devanagari script with Marathi lexical/morphological markers.",
            )
        return LanguageDetectionResult(
            language_code="hi",
            language_name=SUPPORTED_LANGUAGES["hi"],
            is_supported=True,
            method="devanagari-lexical",
            note="Detected Devanagari script with Hindi lexical markers.",
        )

    # Latin script: distinguish English from unsupported European/Latin-script languages
    latin_words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", cleaned.lower())
    en_hits = sum(1 for w in latin_words if w in _ENGLISH_MARKERS)
    non_en_hits = sum(1 for w in latin_words if w in _NON_ENGLISH_LATIN_MARKERS)
    has_non_ascii_latin = any(0x00C0 <= ord(ch) <= 0x024F for ch in cleaned)

    if (non_en_hits >= 2 and en_hits == 0) or (has_non_ascii_latin and non_en_hits > en_hits):
        return LanguageDetectionResult(
            language_code="unsupported",
            language_name="Unsupported (Non-English Latin)",
            is_supported=False,
            method="latin-lexical",
            note=(
                "Detected non-English Latin-script text. Swapdel supports English, Hindi, and Marathi only."
            ),
        )

    return LanguageDetectionResult(
        language_code="en",
        language_name=SUPPORTED_LANGUAGES["en"],
        is_supported=True,
        method="latin-lexical",
        note="Detected English.",
    )
