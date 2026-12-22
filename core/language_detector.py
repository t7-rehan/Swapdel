"""Language detection for EN, HI/MR (Devanagari & Romanized), mixed text, and manual fallback."""

from dataclasses import dataclass
import re

from config.settings import SUPPORTED_LANGUAGES


class UnsupportedLanguageError(ValueError):
    """Raised when a customer ticket is in an unsupported language."""


class AmbiguousLanguageError(UnsupportedLanguageError):
    """Raised when confidence is too low or mixed-language cues require manual language selection."""


@dataclass(frozen=True)
class LanguageDetectionResult:
    """Detected language metadata for a customer message."""

    language_code: str
    language_name: str
    is_supported: bool
    method: str
    note: str
    confidence: float = 1.0
    is_mixed: bool = False
    requires_manual_selection: bool = False


_MARATHI_WORDS = {
    "आहे", "आहेत", "नाही", "मला", "माझा", "माझी", "माझे", "माझ्या",
    "तुम्ही", "तुमचे", "तुमच्या", "तुम्हाला", "मिळाले", "मिळाली", "आले",
    "आलेली", "येत", "येतो", "झाले", "झालेले", "करता", "करा", "करू",
    "शकत", "कधी", "का", "अजून", "दोनदा", "कापले", "गेले", "परतावा",
    "माहिती", "द्याल", "सांगा", "तपासा", "वापरता", "होत", "तरी",
    "बद्दल", "साठी", "उघडताना", "खात्यात", "मदतीबद्दल", "जलद", "मी",
}

_HINDI_WORDS = {
    "है", "हैं", "हूँ", "नहीं", "मुझे", "मेरा", "मेरी", "मेरे", "आप",
    "आपका", "आपकी", "आपके", "मिला", "मिली", "आया", "रहा", "रही",
    "रहे", "हुआ", "हुई", "गया", "गई", "गए", "किया", "करें", "कर",
    "पा", "सकता", "कब", "क्यों", "अभी", "तक", "दो", "बार", "काट",
    "लिए", "चाहिए", "बताएं", "कृपया", "खाते", "पहुंचा", "चुकी",
    "जबकि", "खोलता", "जाता", "धन्यवाद", "सेवा", "जांच", "मैं",
}

_MARATHI_SUFFIXES = ("च्या", "ची", "चे", "तून", "बद्दल", "साठी", "मध्ये", "ला", "ना")

_ROMAN_HINDI_WORDS = {
    "hai", "hain", "hoon", "hun", "mera", "meri", "mere", "gaya", "gayi", "gaye",
    "aaya", "aayi", "aaye", "raha", "rahi", "rahe", "karna", "karein", "karo",
    "kijiye", "chahiye", "milega", "milegi", "mil", "abhi", "tak", "baar", "kat",
    "kaat", "kya", "kab", "kyu", "kyun", "kahan", "kaun", "kripya", "batao",
    "bataiye", "mujhe", "humko", "aapka", "aapki", "aapke", "unka", "bhi",
    "bhai", "yaar", "dikha", "chal", "pata", "jaldi", "ho", "liya", "liye",
}

_ROMAN_MARATHI_WORDS = {
    "aahe", "aahet", "ahe", "ahet", "maza", "mazha", "mazi", "mazhi", "maze",
    "mazya", "majha", "majhi", "majhe", "aala", "aali", "aale", "ala", "ali",
    "ale", "ajun", "donda", "kaple", "kapla", "gela", "geli", "gele", "gelela",
    "krupaya", "krupya", "kara", "karayche", "kadhi", "kasa", "kashi", "kase",
    "tumcha", "tumchi", "tumche", "tumhala", "mala", "parat", "milnar", "milanar",
    "sanga", "tapasa", "ughadat", "hot", "hota", "hoti", "baddal", "lavkar",
    "yet", "yete", "zala", "zali", "zale", "zhala", "zhale", "pahije", "naahi",
}

_SHARED_INDIAN_ROMAN_WORDS = {"nahi", "nahin", "paise", "paisa", "madad", "madat", "samasya"}

_NON_ENGLISH_LATIN_MARKERS = {
    "hola", "gracias", "por", "para", "quiero", "tengo", "donde", "esta", "pedido", "ayuda",
    "bonjour", "merci", "mon", "commande", "pourquoi", "avec", "est", "pas", "suis",
    "hallo", "danke", "bitte", "meine", "bestellung", "nicht", "warum", "ich",
    "obrigado", "olá", "meu", "não", "está", "como", "preciso", "ciao", "grazie",
}

_ENGLISH_GRAMMAR_WORDS = {
    "the", "is", "are", "was", "were", "am", "be", "been", "have", "has", "had",
    "do", "does", "did", "can", "could", "will", "would", "should", "may", "might",
    "my", "i", "me", "you", "your", "we", "our", "they", "their", "this", "that",
    "these", "those", "and", "or", "but", "if", "when", "where", "why", "how",
    "what", "who", "which", "for", "from", "with", "without", "to", "in", "on",
    "at", "of", "by", "about", "not", "never", "no", "cannot", "can't", "don't",
    "didn't", "it", "it's", "whenever", "because", "even", "though", "just",
    "around", "today", "tell", "want", "need", "get", "got", "received", "arrived",
    "passed", "forgot", "access", "valid", "triggering", "twice", "once", "again",
    "hi", "hello", "thank", "thanks", "trying", "please", "any", "anyone", "there",
    "already", "still", "days", "four", "two", "three", "same", "very", "really",
    "furious", "annoyed", "disgusted", "unhappy", "confusing", "terrible", "layout",
    "phrasing", "looks", "right", "while", "now", "broken", "damaged", "missing",
}

_SUPPORT_DOMAIN_WORDS = {
    "order", "payment", "refund", "account", "login", "password", "package",
    "delivery", "app", "card", "charge", "charged", "double", "deduct", "deducted",
    "fail", "failed", "failure", "error", "bug", "invoice", "bill", "billing",
    "ticket", "support", "cancel", "cancelled", "parcel", "tracking", "delayed",
    "crash", "crashes", "server", "outage", "system", "down", "check", "update",
    "verify", "help", "problem", "issue", "urgent", "immediately", "data", "loss",
    "policy", "return", "pricing", "plan", "plans", "hours", "portal", "work",
    "production", "wiped", "deleted", "breach", "security", "unauthorized", "admin",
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


def _score_devanagari(text: str) -> tuple[int, int]:
    tokens = re.findall(r"[\u0900-\u097F]+", text)
    mr_score = 3 if "\u0933" in text else 0
    hi_score = 0
    for tok in tokens:
        if tok in _MARATHI_WORDS:
            mr_score += 2
        if tok in _HINDI_WORDS:
            hi_score += 2
        if any(tok.endswith(suf) and len(tok) > len(suf) + 1 for suf in _MARATHI_SUFFIXES):
            mr_score += 1
    return hi_score, mr_score


def detect_language(text: str) -> LanguageDetectionResult:
    """Detect English, Hindi, or Marathi (Devanagari, Romanized, or mixed) with ambiguity guard."""
    cleaned = text.strip() if isinstance(text, str) else ""
    if not cleaned:
        return LanguageDetectionResult(
            language_code="unsupported",
            language_name="Unknown",
            is_supported=False,
            method="empty-check",
            note="Empty text cannot be detected.",
            confidence=0.0,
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
            confidence=0.95,
        )

    latin_words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", cleaned.lower())

    if dev > 0:
        hi_score, mr_score = _score_devanagari(cleaned)
        is_mixed_script = len(latin_words) >= 2 and lat >= 4
        if mr_score > hi_score:
            return LanguageDetectionResult(
                language_code="mr",
                language_name=f"{SUPPORTED_LANGUAGES['mr']} (Mixed)" if is_mixed_script else SUPPORTED_LANGUAGES["mr"],
                is_supported=True,
                method="devanagari-mixed" if is_mixed_script else "devanagari-lexical",
                note=(
                    "Detected code-switched Marathi (Devanagari + English terms); routing to multilingual model."
                    if is_mixed_script
                    else "Detected Devanagari script with Marathi lexical/morphological markers."
                ),
                confidence=0.88 if is_mixed_script else 0.92,
                is_mixed=is_mixed_script,
            )
        if hi_score > 0 or dev >= lat:
            return LanguageDetectionResult(
                language_code="hi",
                language_name=f"{SUPPORTED_LANGUAGES['hi']} (Mixed)" if is_mixed_script else SUPPORTED_LANGUAGES["hi"],
                is_supported=True,
                method="devanagari-mixed" if is_mixed_script else "devanagari-lexical",
                note=(
                    "Detected code-switched Hindi (Devanagari + English terms); routing to multilingual model."
                    if is_mixed_script
                    else "Detected Devanagari script with Hindi lexical markers."
                ),
                confidence=0.85 if is_mixed_script else 0.90,
                is_mixed=is_mixed_script,
            )

    # Pure Latin script: never default blindly to English without positive evidence
    en_func = sum(1 for w in latin_words if w in _ENGLISH_GRAMMAR_WORDS)
    en_dom = sum(1 for w in latin_words if w in _SUPPORT_DOMAIN_WORDS)
    non_en_hits = sum(1 for w in latin_words if w in _NON_ENGLISH_LATIN_MARKERS)
    has_non_ascii_latin = any(0x00C0 <= ord(ch) <= 0x024F for ch in cleaned)

    roman_hi = sum(2 for w in latin_words if w in _ROMAN_HINDI_WORDS)
    roman_mr = sum(2 for w in latin_words if w in _ROMAN_MARATHI_WORDS)
    shared_ind = sum(1 for w in latin_words if w in _SHARED_INDIAN_ROMAN_WORDS)
    hi_total = roman_hi + shared_ind
    mr_total = roman_mr + shared_ind

    if (non_en_hits >= 2 and non_en_hits > en_func and hi_total == 0 and mr_total == 0) or (
        has_non_ascii_latin and non_en_hits > en_func + en_dom
    ):
        return LanguageDetectionResult(
            language_code="unsupported",
            language_name="Unsupported (Non-English Latin)",
            is_supported=False,
            method="latin-lexical",
            note="Detected non-English Latin-script text. Swapdel supports English, Hindi, and Marathi only.",
            confidence=0.90,
        )

    # Strong Romanized Marathi vs Romanized Hindi
    max_ind = max(hi_total, mr_total)
    if max_ind >= 3:
        # True balanced ambiguity: heavy English grammar + Romanized Indian cues OR HI ~= MR tie
        if en_func >= 3 and max_ind >= 4:
            return LanguageDetectionResult(
                language_code="ambiguous",
                language_name="Ambiguous (Mixed / Code-Switched)",
                is_supported=False,
                method="mixed-code-switch",
                note=(
                    "Detected heavy code-switching between English and Romanized Hindi/Marathi. "
                    "Select a target language manually (English, Hindi, or Marathi) before routing."
                ),
                confidence=0.45,
                is_mixed=True,
                requires_manual_selection=True,
            )
        if roman_hi > 0 and roman_mr > 0 and abs(hi_total - mr_total) <= 1:
            return LanguageDetectionResult(
                language_code="ambiguous",
                language_name="Ambiguous (Romanized HI/MR)",
                is_supported=False,
                method="romanized-tie",
                note=(
                    "Detected overlapping Romanized Hindi and Marathi cues. "
                    "Please select Hindi (hi) or Marathi (mr) manually."
                ),
                confidence=0.40,
                is_mixed=True,
                requires_manual_selection=True,
            )
        has_domain_mix = (en_dom + en_func) > 0
        if mr_total > hi_total:
            return LanguageDetectionResult(
                language_code="mr",
                language_name="Marathi (Romanized)",
                is_supported=True,
                method="romanized-marathi",
                note=(
                    "Detected Romanized Marathi (code-switched with support terms); routing to multilingual pipeline."
                    if has_domain_mix
                    else "Detected Romanized Marathi; routing to multilingual pipeline."
                ),
                confidence=0.78,
                is_mixed=has_domain_mix,
            )
        return LanguageDetectionResult(
            language_code="hi",
            language_name="Hindi (Romanized)",
            is_supported=True,
            method="romanized-hindi",
            note=(
                "Detected Romanized Hindi (code-switched with support terms); routing to multilingual pipeline."
                if has_domain_mix
                else "Detected Romanized Hindi; routing to multilingual pipeline."
            ),
            confidence=0.78,
            is_mixed=has_domain_mix,
        )

    # English acceptance requires positive English cues (never blind Latin fallback)
    if en_func >= 1 or (en_dom >= 1 and len(latin_words) <= 6) or (en_dom >= 2):
        return LanguageDetectionResult(
            language_code="en",
            language_name=SUPPORTED_LANGUAGES["en"],
            is_supported=True,
            method="latin-lexical",
            note="Detected English.",
            confidence=0.90 if en_func >= 2 else 0.72,
        )

    return LanguageDetectionResult(
        language_code="ambiguous",
        language_name="Uncertain (Select Language)",
        is_supported=False,
        method="low-confidence-latin",
        note=(
            "Unable to confidently determine whether this message is English, Romanized Hindi, "
            "or Romanized Marathi. Please select a manual language option."
        ),
        confidence=0.25,
        requires_manual_selection=True,
    )
