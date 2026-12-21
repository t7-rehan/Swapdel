"""Ticket analyzer coordinating language detection, model selection, inference, and rules."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config.settings import MAX_MESSAGE_LENGTH, MIN_MESSAGE_LENGTH, SLA_TARGET_HOURS
from core.business_rules import evaluate_business_rules
from core.language_detector import UnsupportedLanguageError, detect_language
from core.model_router import ModelRouter


@dataclass
class TicketAnalysisResult:
    """Structured output from the multilingual ticket analysis pipeline."""

    message: str
    predicted_category: str
    category_model_score: float
    alternative_categories: List[Dict[str, Any]]
    all_category_scores: List[Tuple[str, float]]
    predicted_sentiment: str
    sentiment_model_score: float
    sentiment_scores: Dict[str, float]
    assigned_department: str
    suggested_priority: str
    priority_reason: str
    human_review_status: str
    review_reason: str
    classifier_model_id: str
    sentiment_model_id: str
    model_loading_time_ms: float
    inference_time_ms: float
    classifier_load_ms: float
    sentiment_load_ms: float
    classifier_inference_ms: float
    sentiment_inference_ms: float
    detected_language: str = "en"
    language_name: str = "English"
    language_note: str = ""
    translated_message: str = ""
    translation_model_id: str = ""
    translation_load_ms: float = 0.0
    translation_inference_ms: float = 0.0
    urgency_signals: List[str] = field(default_factory=list)
    urgency_evidence: List[str] = field(default_factory=list)
    priority_basis: str = "Deterministic Business Rule"
    priority_confidence_note: str = ""
    priority_review_required: bool = False
    priority_review_reason: str = ""
    sla_target_hours: float = 24.0


def validate_ticket_message(message: str) -> str:
    """Validate and normalize customer support message text."""
    if not isinstance(message, str):
        raise ValueError("Customer message must be a string.")
    cleaned = message.strip()
    if len(cleaned) < MIN_MESSAGE_LENGTH:
        raise ValueError(f"Message must be at least {MIN_MESSAGE_LENGTH} characters.")
    if len(cleaned) > MAX_MESSAGE_LENGTH:
        raise ValueError(f"Message must not exceed {MAX_MESSAGE_LENGTH} characters.")
    return cleaned


class TicketAnalyzer:
    """Coordinates language detection, model selection, classification, sentiment, and rules."""

    def __init__(self, router: Optional[ModelRouter] = None) -> None:
        self._router = router or ModelRouter()

    def analyze(
        self, message: str, translate_to_english: bool = False
    ) -> TicketAnalysisResult:
        """Execute language-aware AI pipeline while preserving original customer text."""
        cleaned = validate_ticket_message(message)

        lang = detect_language(cleaned)
        if not lang.is_supported:
            raise UnsupportedLanguageError(lang.note)

        clf_res = self._router.classify_ticket(cleaned, language_code=lang.language_code)
        sent_res = self._router.analyze_sentiment(cleaned, language_code=lang.language_code)

        translated_text = ""
        trans_model_id = ""
        trans_load_ms = 0.0
        trans_inf_ms = 0.0
        if translate_to_english and lang.language_code != "en":
            tr_res = self._router.translate_to_english(cleaned)
            translated_text = tr_res["translated_text"]
            trans_model_id = tr_res["model_id"]
            trans_load_ms = tr_res["load_time_ms"]
            trans_inf_ms = tr_res["inference_time_ms"]

        rules_res = evaluate_business_rules(
            message=cleaned,
            ranked_scores=clf_res["all_scores"],
            sentiment=sent_res["predicted_sentiment"],
            sentiment_score=sent_res["model_score"],
            predicted_category=clf_res["predicted_category"],
        )

        total_load_ms = clf_res["load_time_ms"] + sent_res["load_time_ms"] + trans_load_ms
        total_inf_ms = clf_res["inference_time_ms"] + sent_res["inference_time_ms"] + trans_inf_ms

        return TicketAnalysisResult(
            message=cleaned,
            predicted_category=clf_res["predicted_category"],
            category_model_score=clf_res["model_score"],
            alternative_categories=clf_res["alternatives"],
            all_category_scores=clf_res["all_scores"],
            predicted_sentiment=sent_res["predicted_sentiment"],
            sentiment_model_score=sent_res["model_score"],
            sentiment_scores=sent_res["scores"],
            assigned_department=rules_res.department,
            suggested_priority=rules_res.priority,
            priority_reason=rules_res.priority_reason,
            human_review_status=rules_res.human_review_status,
            review_reason=rules_res.review_reason,
            classifier_model_id=clf_res["model_id"],
            sentiment_model_id=sent_res["model_id"],
            model_loading_time_ms=total_load_ms,
            inference_time_ms=total_inf_ms,
            classifier_load_ms=clf_res["load_time_ms"],
            sentiment_load_ms=sent_res["load_time_ms"],
            classifier_inference_ms=clf_res["inference_time_ms"],
            sentiment_inference_ms=sent_res["inference_time_ms"],
            detected_language=lang.language_code,
            language_name=lang.language_name,
            language_note=lang.note,
            translated_message=translated_text,
            translation_model_id=trans_model_id,
            translation_load_ms=trans_load_ms,
            translation_inference_ms=trans_inf_ms,
            urgency_signals=list(rules_res.urgency_signals),
            urgency_evidence=list(rules_res.urgency_evidence),
            priority_basis=rules_res.priority_basis,
            priority_confidence_note=rules_res.priority_confidence_note,
            priority_review_required=rules_res.priority_review_required,
            priority_review_reason=rules_res.priority_review_reason,
            sla_target_hours=float(
                SLA_TARGET_HOURS.get(rules_res.priority, SLA_TARGET_HOURS["Medium"])
            ),
        )
