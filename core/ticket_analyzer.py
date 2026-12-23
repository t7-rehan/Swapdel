"""Ticket analyzer coordinating language detection, model selection, inference, and rules."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    DEFAULT_ROUTING_STRATEGY,
    MAX_MESSAGE_LENGTH,
    MIN_MESSAGE_LENGTH,
    SLA_TARGET_HOURS,
    SUPPORTED_LANGUAGES,
)
from core.business_rules import evaluate_business_rules
from core.dynamic_routing import validate_routing_strategy
from core.explainability import generate_classification_explanation
from core.language_detector import (
    AmbiguousLanguageError,
    LanguageDetectionResult,
    UnsupportedLanguageError,
    detect_language,
)
from core.model_router import ModelRouter
from core.versioning import build_inference_config_snapshot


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
    classifier_revision: str = ""
    sentiment_revision: str = ""
    translation_revision: str = ""
    model_revisions: Dict[str, Dict[str, str]] = field(default_factory=dict)
    inference_config: Dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""
    explainability: Dict[str, Any] = field(default_factory=dict)
    routing_strategy: str = DEFAULT_ROUTING_STRATEGY
    routing_decisions: Dict[str, Any] = field(default_factory=dict)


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
        self,
        message: str,
        translate_to_english: bool = False,
        language_override: Optional[str] = None,
        uncertain_score_threshold: Optional[float] = None,
        hypothesis_template: Optional[str] = None,
        sla_targets: Optional[Dict[str, float]] = None,
        similarity_threshold: Optional[float] = None,
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
        include_explainability: bool = True,
    ) -> TicketAnalysisResult:
        """Execute language-aware AI pipeline while capturing immutable version/config snapshots."""
        cleaned = validate_ticket_message(message)
        norm_strategy = validate_routing_strategy(routing_strategy)

        if language_override and language_override != "auto":
            if language_override not in SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Unsupported manual language override '{language_override}'. "
                    f"Expected one of: {', '.join(SUPPORTED_LANGUAGES)}."
                )
            lang = LanguageDetectionResult(
                language_code=language_override,
                language_name=f"{SUPPORTED_LANGUAGES[language_override]} (Manual)",
                is_supported=True,
                method="manual-selection",
                note=f"Language explicitly selected by user/caller ({language_override}).",
                confidence=1.0,
            )
        else:
            lang = detect_language(cleaned)
            if not lang.is_supported:
                if lang.requires_manual_selection:
                    raise AmbiguousLanguageError(lang.note)
                raise UnsupportedLanguageError(lang.note)

        clf_res = self._router.classify_ticket(
            cleaned,
            language_code=lang.language_code,
            uncertain_threshold=uncertain_score_threshold,
            hypothesis_template=hypothesis_template,
            routing_strategy=norm_strategy,
        )
        sent_res = self._router.analyze_sentiment(
            cleaned, language_code=lang.language_code, routing_strategy=norm_strategy
        )

        translated_text = ""
        trans_model_id = ""
        trans_rev = ""
        trans_load_ms = 0.0
        trans_inf_ms = 0.0
        trans_routing: Optional[Dict[str, Any]] = None
        if translate_to_english and lang.language_code != "en":
            tr_res = self._router.translate_to_english(
                cleaned, language_code=lang.language_code, routing_strategy=norm_strategy
            )
            translated_text = tr_res["translated_text"]
            trans_model_id = tr_res["model_id"]
            trans_rev = tr_res.get("model_revision", "")
            trans_load_ms = tr_res["load_time_ms"]
            trans_inf_ms = tr_res["inference_time_ms"]
            trans_routing = tr_res.get("routing_decision")

        routing_decisions: Dict[str, Any] = {
            "classification": clf_res.get("routing_decision", {}),
            "sentiment": sent_res.get("routing_decision", {}),
        }
        if trans_routing:
            routing_decisions["translation"] = trans_routing

        rules_res = evaluate_business_rules(
            message=cleaned,
            ranked_scores=clf_res["all_scores"],
            sentiment=sent_res["predicted_sentiment"],
            sentiment_score=sent_res["model_score"],
            predicted_category=clf_res["predicted_category"],
        )

        clf_rev = str(clf_res.get("model_revision", ""))
        sent_rev = str(sent_res.get("model_revision", ""))
        model_revisions: Dict[str, Dict[str, str]] = {
            "classification": {
                "model_id": clf_res["model_id"],
                "revision": clf_rev,
            },
            "sentiment": {
                "model_id": sent_res["model_id"],
                "revision": sent_rev,
            },
        }
        if trans_model_id:
            model_revisions["translation"] = {
                "model_id": trans_model_id,
                "revision": str(trans_rev),
            }

        snap_kwargs: Dict[str, Any] = {
            "language_code": lang.language_code,
            "model_revisions": model_revisions,
            "sla_targets": sla_targets,
            "uncertain_score_threshold": clf_res.get("uncertain_score_threshold"),
            "hypothesis_template": clf_res.get("hypothesis_template"),
        }
        if similarity_threshold is not None:
            snap_kwargs["similarity_threshold"] = similarity_threshold
        inf_config, cfg_hash = build_inference_config_snapshot(**snap_kwargs)

        total_load_ms = clf_res["load_time_ms"] + sent_res["load_time_ms"] + trans_load_ms
        total_inf_ms = clf_res["inference_time_ms"] + sent_res["inference_time_ms"] + trans_inf_ms

        explainability_payload = generate_classification_explanation(
            router=self._router,
            message=cleaned,
            predicted_category=clf_res["predicted_category"],
            category_model_score=clf_res["model_score"],
            alternative_categories=clf_res["alternatives"],
            all_scores=clf_res["all_scores"],
            sentiment=sent_res["predicted_sentiment"],
            sentiment_model_score=sent_res["model_score"],
            sentiment_scores=sent_res["scores"],
            human_review_status=rules_res.human_review_status,
            review_reason=rules_res.review_reason,
            priority=rules_res.priority,
            priority_review_required=rules_res.priority_review_required,
            priority_review_reason=rules_res.priority_review_reason,
            classifier_model_id=clf_res["model_id"],
            language_code=lang.language_code,
            uncertain_score_threshold=clf_res.get("uncertain_score_threshold"),
            hypothesis_template=clf_res.get("hypothesis_template"),
            routing_strategy=norm_strategy,
            run_occlusion=include_explainability,
        )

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
            classifier_revision=clf_rev,
            sentiment_revision=sent_rev,
            translation_revision=str(trans_rev),
            model_revisions=model_revisions,
            inference_config=inf_config,
            config_hash=cfg_hash,
            explainability=explainability_payload,
            routing_strategy=norm_strategy,
            routing_decisions=routing_decisions,
        )
