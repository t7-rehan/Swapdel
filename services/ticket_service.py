"""Ticket lifecycle, human-in-the-loop review, and analytics service."""

from typing import Any, Callable, Dict, List, Optional

from config.settings import (
    CLASSIFIER_MODEL_ID,
    DUPLICATE_RELATION_STATUSES,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_VERSION,
    MULTILINGUAL_EMBEDDING_MODEL_ID,
    MULTILINGUAL_EMBEDDING_VERSION,
    SENTIMENT_MODEL_ID,
    SIMILARITY_THRESHOLD,
    TOP_SIMILAR_LIMIT,
)
from core.model_lab import (
    ModelBenchmarkResult,
    compare_models,
    ensure_lab_presets,
    predictions_dataframe,
    summary_dataframe,
)
from core.model_manager import ModelManager, get_model_manager
from core.model_router import ModelRouter
from core.similarity import rank_similar_tickets
from core.ticket_analyzer import TicketAnalysisResult, TicketAnalyzer, validate_ticket_message
from database.sqlite_store import SQLiteStore


class TicketService:
    """High-level service for ticket analysis, HITL review, registry, and analytics."""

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
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        translate_to_english: bool = False,
    ) -> Dict[str, Any]:
        """Validate, detect language, route models, persist ticket, and find duplicates."""
        cleaned = validate_ticket_message(message)
        if progress_callback:
            progress_callback("Detecting language and preparing AI Model Router...")

        try:
            analysis: TicketAnalysisResult = self._analyzer.analyze(
                cleaned, translate_to_english=translate_to_english
            )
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
                "final_category": analysis.predicted_category,
                "category_model_score": analysis.category_model_score,
                "alternative_scores": analysis.alternative_categories,
                "sentiment": analysis.predicted_sentiment,
                "sentiment_model_score": analysis.sentiment_model_score,
                "sentiment_scores": analysis.sentiment_scores,
                "original_department": analysis.assigned_department,
                "assigned_department": analysis.assigned_department,
                "original_priority": analysis.suggested_priority,
                "suggested_priority": analysis.suggested_priority,
                "priority_reason": analysis.priority_reason,
                "human_review_status": analysis.human_review_status,
                "review_reason": analysis.review_reason,
                "review_outcome": "PENDING",
                "ticket_status": "New",
                "detected_language": analysis.detected_language,
                "language_name": analysis.language_name,
                "translated_message": analysis.translated_message,
                "translation_model_id": analysis.translation_model_id,
                "model_ids": {
                    "classification": analysis.classifier_model_id,
                    "sentiment": analysis.sentiment_model_id,
                    **(
                        {"translation": analysis.translation_model_id}
                        if analysis.translation_model_id
                        else {}
                    ),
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
        if analysis.translation_model_id:
            self._store.log_inference_event(
                ticket_id=ticket_id,
                model_id=analysis.translation_model_id,
                task="translation",
                model_loading_time_ms=analysis.translation_load_ms,
                inference_time_ms=analysis.translation_inference_ms,
                status="SUCCESS",
            )

        similar_tickets = self._embed_and_search(
            ticket_id=ticket_id,
            message=analysis.message,
            language_code=analysis.detected_language,
            similarity_threshold=similarity_threshold,
        )

        return {
            "ticket_id": ticket_id,
            "analysis": analysis,
            "similar_tickets": similar_tickets,
        }

    @staticmethod
    def _embedding_spec_for_language(language_code: str) -> tuple[str, str, str]:
        if language_code in ("hi", "mr"):
            return (
                "multilingual_embedding",
                MULTILINGUAL_EMBEDDING_MODEL_ID,
                MULTILINGUAL_EMBEDDING_VERSION,
            )
        return "embedding", EMBEDDING_MODEL_ID, EMBEDDING_MODEL_VERSION

    def _embed_and_search(
        self,
        ticket_id: int,
        message: str,
        language_code: str = "en",
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        limit: int = TOP_SIMILAR_LIMIT,
    ) -> List[Dict[str, Any]]:
        """Generate language-matched embedding, refresh stale ones, and rank duplicates."""
        emb_key, emb_model_id, emb_ver = self._embedding_spec_for_language(language_code)
        try:
            self.ensure_all_embeddings(
                exclude_ticket_id=ticket_id, language_code=language_code
            )
            emb_res = self._manager.predict(emb_key, message)
            vector = emb_res["output"]
            self._store.log_inference_event(
                ticket_id=ticket_id,
                model_id=emb_res["model_id"],
                task="sentence-embedding",
                model_loading_time_ms=emb_res["load_time_ms"],
                inference_time_ms=emb_res["inference_time_ms"],
                status="SUCCESS",
            )
            self._store.upsert_ticket_embedding(
                ticket_id=ticket_id,
                model_id=emb_model_id,
                model_version=emb_ver,
                embedding=vector,
            )
            stored = self._store.list_ticket_embeddings(
                model_id=emb_model_id,
                model_version=emb_ver,
            )
            return rank_similar_tickets(
                query_embedding=vector,
                stored_records=stored,
                exclude_ticket_id=ticket_id,
                threshold=similarity_threshold,
                limit=limit,
            )
        except Exception as exc:
            self._store.log_inference_event(
                ticket_id=ticket_id,
                model_id=emb_model_id,
                task="sentence-embedding",
                model_loading_time_ms=0.0,
                inference_time_ms=0.0,
                status="FAILED",
                error_message=str(exc),
            )
            return []

    def ensure_all_embeddings(
        self,
        exclude_ticket_id: Optional[int] = None,
        language_code: Optional[str] = None,
    ) -> int:
        """Regenerate missing or stale-version embeddings matching the target model/version."""
        target_lang = language_code or "en"
        emb_key, emb_model_id, emb_ver = self._embedding_spec_for_language(target_lang)
        stale = self._store.list_tickets_needing_embedding(emb_model_id, emb_ver)
        updated_count = 0
        for row in stale:
            tid = int(row["id"])
            if exclude_ticket_id is not None and tid == exclude_ticket_id:
                continue
            ticket = self._store.get_ticket(tid)
            t_lang = (ticket.get("detected_language") if ticket else "en") or "en"
            # Keep EN embeddings in English space unless explicitly updating multilingual tickets
            if language_code is not None and (
                (language_code in ("hi", "mr")) != (t_lang in ("hi", "mr"))
            ):
                continue
            t_key, t_model_id, t_ver = self._embedding_spec_for_language(t_lang)
            emb_res = self._manager.predict(t_key, row["original_message"])
            self._store.upsert_ticket_embedding(
                ticket_id=tid,
                model_id=t_model_id,
                model_version=t_ver,
                embedding=emb_res["output"],
            )
            updated_count += 1
        return updated_count

    def count_stale_embeddings(self) -> int:
        """Return count of tickets lacking up-to-date embeddings for their language's model."""
        tickets = self._store.list_tickets()
        stale_count = 0
        for t in tickets:
            _, model_id, ver = self._embedding_spec_for_language(
                t.get("detected_language") or "en"
            )
            emb = self._store.get_ticket_embedding(int(t["id"]))
            if not emb or emb["model_id"] != model_id or emb["model_version"] != ver:
                stale_count += 1
        return stale_count

    def find_similar_tickets(
        self,
        ticket_id: int,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        limit: int = TOP_SIMILAR_LIMIT,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-K semantically similar existing tickets without comparing self."""
        ticket = self._store.get_ticket(ticket_id)
        if not ticket:
            return []

        lang_code = ticket.get("detected_language") or "en"
        _, emb_model_id, emb_ver = self._embedding_spec_for_language(lang_code)
        try:
            self.ensure_all_embeddings(language_code=lang_code)
        except Exception:
            pass
        emb_row = self._store.get_ticket_embedding(ticket_id)
        if not emb_row:
            return []

        import json

        query_vec = json.loads(emb_row["embedding_json"])
        stored = self._store.list_ticket_embeddings(
            model_id=emb_model_id,
            model_version=emb_ver,
        )
        return rank_similar_tickets(
            query_embedding=query_vec,
            stored_records=stored,
            exclude_ticket_id=ticket_id,
            threshold=similarity_threshold,
            limit=limit,
        )

    def confirm_duplicate_relation(
        self,
        ticket_id: int,
        related_ticket_id: Optional[int],
        status: str,
    ) -> bool:
        """Record agent confirmation/dismissal of duplicate relation (never deletes tickets)."""
        if status not in DUPLICATE_RELATION_STATUSES:
            raise ValueError(f"Invalid duplicate status: {status}")
        if related_ticket_id is not None and related_ticket_id == ticket_id:
            raise ValueError("A ticket cannot be marked as a duplicate of itself.")
        return self._store.update_duplicate_relation(ticket_id, status, related_ticket_id)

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
        review_outcome: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search and filter tickets across status, routing, and human-review states."""
        return self._store.list_tickets(
            search_query=search_query,
            category=category,
            department=department,
            priority=priority,
            ticket_status=ticket_status,
            human_review_status=human_review_status,
            review_outcome=review_outcome,
        )

    def submit_human_review(
        self,
        ticket_id: int,
        final_category: Optional[str] = None,
        final_department: Optional[str] = None,
        final_priority: Optional[str] = None,
        ticket_status: Optional[str] = None,
        reviewer_notes: str = "",
        approve_ai: bool = False,
    ) -> Dict[str, Any]:
        """Record a support agent's review decision while preserving original AI predictions."""
        ticket = self._store.get_ticket(ticket_id)
        if not ticket:
            raise ValueError(f"Ticket #{ticket_id} not found.")

        orig_cat = ticket["predicted_category"]
        orig_dept = ticket.get("original_department") or ticket["assigned_department"]
        orig_prio = ticket.get("original_priority") or ticket["suggested_priority"]

        if approve_ai:
            chosen_cat = orig_cat
            chosen_dept = orig_dept
            chosen_prio = orig_prio
            outcome = "ACCEPTED"
        else:
            chosen_cat = final_category or (ticket.get("final_category") or orig_cat)
            chosen_dept = final_department or ticket["assigned_department"]
            chosen_prio = final_priority or ticket["suggested_priority"]
            changed = (
                chosen_cat != orig_cat
                or chosen_dept != orig_dept
                or chosen_prio != orig_prio
            )
            outcome = "CORRECTED" if changed else "ACCEPTED"

        cleaned_notes = reviewer_notes.strip()
        updates: Dict[str, Any] = {
            "final_category": chosen_cat,
            "assigned_department": chosen_dept,
            "suggested_priority": chosen_prio,
            "human_review_status": "REVIEWED",
            "review_outcome": outcome,
            "reviewer_notes": cleaned_notes,
            "mark_reviewed": True,
        }
        if ticket_status:
            updates["ticket_status"] = ticket_status

        self._store.update_ticket_fields(ticket_id, updates)
        self._store.record_feedback(
            {
                "ticket_id": ticket_id,
                "original_category": orig_cat,
                "final_category": chosen_cat,
                "category_model_score": ticket["category_model_score"],
                "original_sentiment": ticket["sentiment"],
                "original_department": orig_dept,
                "final_department": chosen_dept,
                "original_priority": orig_prio,
                "final_priority": chosen_prio,
                "reviewer_notes": cleaned_notes,
                "review_outcome": outcome,
            }
        )
        return self._store.get_ticket(ticket_id) or ticket

    def update_ticket_status(self, ticket_id: int, status: str) -> bool:
        """Update ticket status (New, In Progress, Resolved)."""
        return self._store.update_ticket_fields(ticket_id, {"ticket_status": status})

    def update_department(self, ticket_id: int, department: str) -> bool:
        """Update assigned department without overwriting original_department."""
        return self._store.update_ticket_fields(ticket_id, {"assigned_department": department})

    def update_priority(self, ticket_id: int, priority: str) -> bool:
        """Update suggested priority without overwriting original_priority."""
        return self._store.update_ticket_fields(ticket_id, {"suggested_priority": priority})

    def update_human_review_status(self, ticket_id: int, review_status: str) -> bool:
        """Update human review status."""
        return self._store.update_ticket_fields(
            ticket_id, {"human_review_status": review_status}
        )

    def get_registered_models(self, include_experimental: bool = False) -> List[Dict[str, Any]]:
        """Return live state for registered models in ModelManager."""
        return self._manager.list_models(include_experimental=include_experimental)

    def ensure_model_lab_presets(self) -> List[Dict[str, Any]]:
        """Ensure baseline Model Lab candidates exist alongside production models."""
        ensure_lab_presets(self._manager)
        return self._manager.list_models(include_experimental=True)

    def register_lab_model(
        self, model_id: str, task: str, validate_now: bool = False
    ) -> Dict[str, Any]:
        """Dynamically register (and optionally validate/load) a Hugging Face model for Model Lab."""
        entry = self._manager.register_experimental_model(model_id=model_id, task=task)
        if validate_now:
            self._manager.validate_model_compatibility(entry.key, device_preference="cpu")
        return {
            "key": entry.key,
            "display_name": entry.display_name,
            "model_id": entry.model_id,
            "task": entry.task,
            "status": "Loaded" if entry.pipeline_obj is not None else "Unloaded",
            "device": entry.device,
        }

    def is_cuda_available(self) -> bool:
        """Return whether CUDA GPU execution is available on this machine."""
        return self._manager.is_cuda_available()

    def run_model_lab_comparison(
        self,
        model_keys: List[str],
        dataset: List[Any],
        task: str,
        device_preference: str = "cpu",
        measure_cold_start: bool = True,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Run a multi-model benchmark in Model Lab without modifying production routing."""
        results: List[ModelBenchmarkResult] = compare_models(
            manager=self._manager,
            model_keys=model_keys,
            dataset=dataset,
            task=task,
            device_preference=device_preference,
            measure_cold_start=measure_cold_start,
            progress_callback=progress_callback,
        )
        return {
            "results": results,
            "summary_df": summary_dataframe(results),
            "predictions_df": predictions_dataframe(results),
        }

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

    def list_feedback_records(self) -> List[Dict[str, Any]]:
        """Return stored human-review feedback records for evaluation."""
        return self._store.list_feedback()

    def get_overview_stats(self) -> Dict[str, Any]:
        """Compute actual ticket statistics from SQLite (never fabricated)."""
        tickets = self._store.list_tickets()
        total = len(tickets)
        if total == 0:
            return {
                "total_tickets": 0,
                "needs_review_count": 0,
                "auto_approved_count": 0,
                "reviewed_count": 0,
                "corrected_count": 0,
                "accepted_count": 0,
                "avg_inference_ms": None,
                "top_department": None,
            }

        needs_review = sum(1 for t in tickets if t["human_review_status"] == "NEEDS_REVIEW")
        auto_approved = sum(1 for t in tickets if t["human_review_status"] == "AUTO_APPROVED")
        reviewed = sum(1 for t in tickets if t["human_review_status"] == "REVIEWED")
        corrected = sum(1 for t in tickets if t.get("review_outcome") == "CORRECTED")
        accepted = sum(1 for t in tickets if t.get("review_outcome") == "ACCEPTED")
        avg_ms = sum(float(t["inference_time_ms"]) for t in tickets) / total
        dept_counts: Dict[str, int] = {}
        for t in tickets:
            d = t["assigned_department"]
            dept_counts[d] = dept_counts.get(d, 0) + 1
        top_dept = max(dept_counts, key=dept_counts.get)
        return {
            "total_tickets": total,
            "needs_review_count": needs_review,
            "auto_approved_count": auto_approved,
            "reviewed_count": reviewed,
            "corrected_count": corrected,
            "accepted_count": accepted,
            "avg_inference_ms": avg_ms,
            "top_department": top_dept,
        }

    def get_review_analytics(self) -> Dict[str, Any]:
        """Compute human-in-the-loop feedback metrics strictly from SQLite data."""
        tickets = self._store.list_tickets()
        total = len(tickets)
        reviewed = [t for t in tickets if t["human_review_status"] == "REVIEWED"]
        accepted = [t for t in reviewed if t.get("review_outcome") == "ACCEPTED"]
        corrected = [t for t in reviewed if t.get("review_outcome") == "CORRECTED"]

        reviewed_n = len(reviewed)
        accepted_pct = (len(accepted) / reviewed_n * 100.0) if reviewed_n else None
        corrected_pct = (len(corrected) / reviewed_n * 100.0) if reviewed_n else None

        avg_conf_accepted = (
            sum(float(t["category_model_score"]) for t in accepted) / len(accepted)
            if accepted
            else None
        )
        avg_conf_corrected = (
            sum(float(t["category_model_score"]) for t in corrected) / len(corrected)
            if corrected
            else None
        )

        # Track most frequently corrected original AI categories
        corr_cat_counts: Dict[str, int] = {}
        for t in corrected:
            orig = t["predicted_category"]
            final = t.get("final_category") or orig
            if final != orig or t.get("review_outcome") == "CORRECTED":
                corr_cat_counts[orig] = corr_cat_counts.get(orig, 0) + 1

        most_corrected = sorted(
            [{"category": k, "corrections": v} for k, v in corr_cat_counts.items()],
            key=lambda x: x["corrections"],
            reverse=True,
        )

        dept_counts: Dict[str, int] = {}
        for t in tickets:
            d = t["assigned_department"]
            dept_counts[d] = dept_counts.get(d, 0) + 1
        top_departments = sorted(
            [{"department": k, "tickets": v} for k, v in dept_counts.items()],
            key=lambda x: x["tickets"],
            reverse=True,
        )

        return {
            "total_tickets": total,
            "needs_review_count": sum(
                1 for t in tickets if t["human_review_status"] == "NEEDS_REVIEW"
            ),
            "auto_approved_count": sum(
                1 for t in tickets if t["human_review_status"] == "AUTO_APPROVED"
            ),
            "reviewed_count": reviewed_n,
            "accepted_count": len(accepted),
            "corrected_count": len(corrected),
            "accepted_pct": accepted_pct,
            "corrected_pct": corrected_pct,
            "avg_conf_accepted": avg_conf_accepted,
            "avg_conf_corrected": avg_conf_corrected,
            "most_corrected_categories": most_corrected,
            "top_departments": top_departments,
        }
