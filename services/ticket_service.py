"""Ticket lifecycle and observability service connecting UI to backend and SQLite."""

from typing import Any, Callable, Dict, List, Optional

from config.settings import CLASSIFIER_MODEL_ID, SENTIMENT_MODEL_ID
from core.model_manager import ModelManager, get_model_manager
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalysisResult, TicketAnalyzer, validate_ticket_message
from database.sqlite_store import SQLiteStore


class TicketService:
    """High-level service for ticket analysis, persistence, registry, and monitoring."""

    def __init__(
        self,
        analyzer: Optional[TicketAnalyzer] = None,
        store: Optional[SQLiteStore] = None,
        manager: Optional[ModelManager] = None,
    ) -> None:
        self._manager = manager or get_model_manager()
        self._analyzer = analyzer or TicketAnalyzer(router=ModelRouter(manager=self._manager))
        self._store = store or SQLiteStore()

    def create_ticket(
        self,
        message: str,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Validate, run AI inference, persist ticket, and log inference events."""
        cleaned = validate_ticket_message(message)
        if progress_callback:
            progress_callback("Validating message and preparing AI Model Router...")

        try:
            if progress_callback:
                progress_callback(f"Running {CLASSIFIER_MODEL_ID} & {SENTIMENT_MODEL_ID}...")
            analysis: TicketAnalysisResult = self._analyzer.analyze(cleaned)
        except Exception as exc:
            self._store.log_inference_event(
                ticket_id=None,
                model_id=f"{CLASSIFIER_MODEL_ID} | {SENTIMENT_MODEL_ID}",
                task="ticket-analysis-pipeline",
                model_loading_time_ms=0.0,
                inference_time_ms=0.0,
                status="FAILED",
                error_message=str(exc),
            )
            raise

        if progress_callback:
            progress_callback("Applying business rules and saving ticket to SQLite...")

        ticket_id = self._store.insert_ticket(
            {
                "original_message": analysis.message,
                "predicted_category": analysis.predicted_category,
                "category_model_score": analysis.category_model_score,
                "alternative_scores": analysis.alternative_categories,
                "sentiment": analysis.predicted_sentiment,
                "sentiment_model_score": analysis.sentiment_model_score,
                "sentiment_scores": analysis.sentiment_scores,
                "assigned_department": analysis.assigned_department,
                "suggested_priority": analysis.suggested_priority,
                "priority_reason": analysis.priority_reason,
                "human_review_status": analysis.human_review_status,
                "review_reason": analysis.review_reason,
                "ticket_status": "New",
                "model_ids": {
                    "classification": analysis.classifier_model_id,
                    "sentiment": analysis.sentiment_model_id,
                },
                "model_loading_time_ms": analysis.model_loading_time_ms,
                "inference_time_ms": analysis.inference_time_ms,
            }
        )

        self._store.log_inference_event(
            ticket_id=ticket_id,
            model_id=analysis.classifier_model_id,
            task="zero-shot-classification",
            model_loading_time_ms=analysis.classifier_load_ms,
            inference_time_ms=analysis.classifier_inference_ms,
            status="SUCCESS",
        )
        self._store.log_inference_event(
            ticket_id=ticket_id,
            model_id=analysis.sentiment_model_id,
            task="sentiment-analysis",
            model_loading_time_ms=analysis.sentiment_load_ms,
            inference_time_ms=analysis.sentiment_inference_ms,
            status="SUCCESS",
        )

        return {"ticket_id": ticket_id, "analysis": analysis}

    def get_ticket(self, ticket_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single ticket by ID."""
        return self._store.get_ticket(ticket_id)

    def list_tickets(self) -> List[Dict[str, Any]]:
        """List all tickets ordered newest-first."""
        return self._store.list_tickets()

    def filter_tickets(
        self,
        search_query: Optional[str] = None,
        category: Optional[str] = None,
        department: Optional[str] = None,
        priority: Optional[str] = None,
        ticket_status: Optional[str] = None,
        human_review_status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search and filter tickets by multiple criteria."""
        return self._store.list_tickets(
            search_query=search_query,
            category=category,
            department=department,
            priority=priority,
            ticket_status=ticket_status,
            human_review_status=human_review_status,
        )

    def update_ticket_status(self, ticket_id: int, status: str) -> bool:
        """Update ticket status (New, In Progress, Resolved)."""
        return self._store.update_ticket_fields(ticket_id, {"ticket_status": status})

    def update_department(self, ticket_id: int, department: str) -> bool:
        """Update assigned department."""
        return self._store.update_ticket_fields(ticket_id, {"assigned_department": department})

    def update_priority(self, ticket_id: int, priority: str) -> bool:
        """Update suggested priority."""
        return self._store.update_ticket_fields(ticket_id, {"suggested_priority": priority})

    def update_human_review_status(self, ticket_id: int, review_status: str) -> bool:
        """Update human review status."""
        return self._store.update_ticket_fields(
            ticket_id, {"human_review_status": review_status}
        )

    def get_registered_models(self) -> List[Dict[str, Any]]:
        """Return live state for all models in ModelManager."""
        return self._manager.list_models()

    def load_registered_model(self, key: str) -> Dict[str, Any]:
        """Warm up / load a specific model into memory."""
        entry = self._manager.load_model(key)
        return {
            "key": entry.key,
            "model_id": entry.model_id,
            "device": entry.device,
            "load_time_ms": entry.load_time_ms,
        }

    def unload_registered_model(self, key: str) -> None:
        """Unload a specific model from cache."""
        self._manager.unload_model(key)

    def clear_model_cache(self) -> None:
        """Clear all cached model pipelines."""
        self._manager.clear_cache()

    def list_inference_events(self) -> List[Dict[str, Any]]:
        """Return all stored inference events."""
        return self._store.list_inference_events()

    def get_overview_stats(self) -> Dict[str, Any]:
        """Compute actual ticket statistics from SQLite (never fabricated)."""
        tickets = self._store.list_tickets()
        total = len(tickets)
        if total == 0:
            return {
                "total_tickets": 0,
                "needs_review_count": 0,
                "avg_inference_ms": None,
                "top_department": None,
            }

        review_count = sum(1 for t in tickets if t["human_review_status"] == "NEEDS_REVIEW")
        avg_ms = sum(float(t["inference_time_ms"]) for t in tickets) / total
        dept_counts: Dict[str, int] = {}
        for t in tickets:
            d = t["assigned_department"]
            dept_counts[d] = dept_counts.get(d, 0) + 1
        top_dept = max(dept_counts, key=dept_counts.get)
        return {
            "total_tickets": total,
            "needs_review_count": review_count,
            "avg_inference_ms": avg_ms,
            "top_department": top_dept,
        }
