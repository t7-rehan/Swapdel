"""Centralized inference router orchestrating classification, sentiment, and rules."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from src.config import CATEGORIES, DB_PATH, MAX_MESSAGE_LENGTH, MIN_MESSAGE_LENGTH
from src.db.database import save_ticket
from src.models.registry import ModelRegistry, get_registry
from src.rules.engine import evaluate_rules


@dataclass
class PipelineResult:
    """Complete trace and output of the 6-step ticket routing pipeline."""

    ticket_id: int
    message: str
    category: str
    category_confidence: float
    all_scores: List[Tuple[str, float]]
    sentiment: str
    sentiment_confidence: float
    department: str
    priority: str
    needs_human_review: bool
    review_reason: str
    classifier_latency_ms: float
    sentiment_latency_ms: float
    total_latency_ms: float


def validate_message(message: str) -> str:
    """Validate and normalize customer message input."""
    if not isinstance(message, str):
        raise ValueError("Message must be text.")
    cleaned = message.strip()
    if len(cleaned) < MIN_MESSAGE_LENGTH:
        raise ValueError(f"Message must be at least {MIN_MESSAGE_LENGTH} characters.")
    if len(cleaned) > MAX_MESSAGE_LENGTH:
        raise ValueError(f"Message must not exceed {MAX_MESSAGE_LENGTH} characters.")
    return cleaned


def route_ticket(
    message: str,
    registry: Optional[ModelRegistry] = None,
    db_path: Path = DB_PATH,
) -> PipelineResult:
    """Run the full 6-step AI routing pipeline and persist the result."""
    cleaned = validate_message(message)
    reg = registry or get_registry()
    t_start = time.perf_counter()

    # Step 1: Zero-shot classification
    t0 = time.perf_counter()
    clf_out = reg.get_pipeline("classifier")(cleaned, candidate_labels=CATEGORIES)
    clf_ms = (time.perf_counter() - t0) * 1000.0
    ranked_scores = list(zip(clf_out["labels"], [float(s) for s in clf_out["scores"]]))

    # Step 2: Sentiment analysis
    t1 = time.perf_counter()
    sent_out = reg.get_pipeline("sentiment")(cleaned)[0]
    sent_ms = (time.perf_counter() - t1) * 1000.0
    sentiment_label = str(sent_out["label"]).upper()
    sentiment_score = float(sent_out["score"])

    # Step 3: Business rules
    decision = evaluate_rules(cleaned, ranked_scores, sentiment_label, sentiment_score)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    top_category, top_conf = ranked_scores[0]
    ticket_id = save_ticket(
        {
            "message": cleaned,
            "category": top_category,
            "category_confidence": top_conf,
            "all_scores": ranked_scores,
            "sentiment": sentiment_label,
            "sentiment_confidence": sentiment_score,
            "department": decision.department,
            "priority": decision.priority,
            "needs_human_review": decision.needs_human_review,
            "review_reason": decision.review_reason,
            "classifier_latency_ms": clf_ms,
            "sentiment_latency_ms": sent_ms,
            "total_latency_ms": total_ms,
        },
        db_path=db_path,
    )

    return PipelineResult(
        ticket_id=ticket_id,
        message=cleaned,
        category=top_category,
        category_confidence=top_conf,
        all_scores=ranked_scores,
        sentiment=sentiment_label,
        sentiment_confidence=sentiment_score,
        department=decision.department,
        priority=decision.priority,
        needs_human_review=decision.needs_human_review,
        review_reason=decision.review_reason,
        classifier_latency_ms=clf_ms,
        sentiment_latency_ms=sent_ms,
        total_latency_ms=total_ms,
    )
