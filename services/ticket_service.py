"""Ticket lifecycle, human-in-the-loop review, and analytics service."""

from datetime import datetime, timezone
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.settings import (
    ALL_CATEGORIES,
    API_MAX_METADATA_BYTES,
    API_MAX_METADATA_KEYS,
    BULK_DEFAULT_BATCH_SIZE,
    CLASSIFIER_MODEL_ID,
    DEFAULT_ROUTING_STRATEGY,
    DEPARTMENT_MAP,
    DUPLICATE_RELATION_STATUSES,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_VERSION,
    ESCALATION_STATUSES,
    HUMAN_REVIEW_STATUSES,
    KB_MIN_SIMILARITY_THRESHOLD,
    KB_RELIABLE_THRESHOLD,
    KB_TOP_K,
    MULTILINGUAL_EMBEDDING_MODEL_ID,
    MULTILINGUAL_EMBEDDING_VERSION,
    PRIORITY_LEVELS,
    ROUTING_STRATEGIES,
    SENTIMENT_MODEL_ID,
    SIMILARITY_THRESHOLD,
    TICKET_STATUSES,
    TOP_SIMILAR_LIMIT,
)
from core.auth import (
    is_kb_auth_configured,
    is_public_deployment,
    require_kb_write_access,
    verify_kb_admin_token,
)
from core.bulk_jobs import BulkJobManager
from core.bulk_processor import (
    BulkCSVSpec,
    BulkProcessingResult,
    BulkProgressSnapshot,
    build_ticket_storage_payload,
    inspect_bulk_csv,
    run_bulk_processing,
)
from core.dynamic_routing import detect_hardware_context, validate_routing_strategy
from core.explainability import generate_classification_explanation
from core.hub_explorer import HubModelExplorer, run_controlled_explorer_inference
from core.knowledge_base import (
    KBRetrievalResult,
    KnowledgeBaseEngine,
    ParsedKBEntry,
    parse_kb_upload,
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
from core.playground import (
    run_playground_comparison,
    run_playground_inference,
)
from core.similarity import rank_similar_tickets
from core.sla import (
    compute_sla_dashboard_metrics,
    evaluate_ticket_sla,
    format_utc_timestamp,
)
from core.ticket_analyzer import TicketAnalysisResult, TicketAnalyzer, validate_ticket_message
from core.versioning import (
    ModelConfigSpec,
    RegressionEvaluationReport,
    build_inference_config_snapshot,
    evaluate_model_configurations,
    resolve_hf_commit_revision,
)
from core.webhooks import WebhookDispatcher
from database.sqlite_store import SQLiteStore


def _validate_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object.")
    if len(metadata) > API_MAX_METADATA_KEYS:
        raise ValueError(f"Metadata cannot exceed {API_MAX_METADATA_KEYS} keys.")
    encoded = json.dumps(metadata, default=str).encode("utf-8")
    if len(encoded) > API_MAX_METADATA_BYTES:
        raise ValueError(f"Metadata exceeds {API_MAX_METADATA_BYTES} bytes.")
    return metadata


class TicketService:
    """High-level service for ticket analysis, HITL review, registry, and analytics."""

    def __init__(
        self,
        analyzer: Optional[TicketAnalyzer] = None,
        store: Optional[SQLiteStore] = None,
        manager: Optional[ModelManager] = None,
        webhooks: Optional[WebhookDispatcher] = None,
    ) -> None:
        self._manager = manager or get_model_manager()
        self._analyzer = analyzer or TicketAnalyzer(router=ModelRouter(manager=self._manager))
        self._store = store or SQLiteStore()
        if hasattr(self._analyzer, "_router") and hasattr(self._analyzer._router, "set_store"):
            self._analyzer._router.set_store(self._store)
        self._kb = KnowledgeBaseEngine(manager=self._manager, store=self._store)
        self._webhooks = webhooks or WebhookDispatcher(store=self._store)
        self._hub_explorer = HubModelExplorer()
        self._bulk_jobs = BulkJobManager(
            analyzer=self._analyzer,
            store=self._store,
            get_sla_targets=self.get_sla_targets,
            get_classification_overrides=self._active_classification_overrides,
        )
        self._sync_active_versions_to_manager()

    def _sync_active_versions_to_manager(self) -> None:
        if not hasattr(self._manager, "set_active_model_version"):
            return
        for item in self._manager.list_models(include_experimental=False):
            active = self._store.get_active_model_version(item["key"])
            if not active:
                continue
            if (
                active["model_id"] != item["model_id"]
                or active["requested_revision"] != item.get("requested_revision", "main")
            ):
                self._manager.set_active_model_version(
                    key=item["key"],
                    model_id=active["model_id"],
                    requested_revision=active["requested_revision"],
                    resolved_revision=active.get("resolved_revision", ""),
                    version_label=active.get("version_label", ""),
                )

    def _active_classification_overrides(self) -> tuple[Optional[float], Optional[str]]:
        active = self._store.get_active_model_version("classification")
        if not active or active.get("approved_by") == "system-default":
            return None, None
        cfg = json.loads(active.get("config_json") or "{}")
        return cfg.get("uncertain_score_threshold"), cfg.get("hypothesis_template")

    def _emit_created_webhooks(
        self,
        ticket_id: int,
        analysis: TicketAnalysisResult,
        sla_info: Dict[str, Any],
        external_ticket_id: str,
        metadata: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        payload = {
            "ticket_id": ticket_id,
            "external_ticket_id": external_ticket_id or None,
            "metadata": metadata,
            "predicted_category": analysis.predicted_category,
            "department": analysis.assigned_department,
            "sentiment": analysis.predicted_sentiment,
            "suggested_priority": analysis.suggested_priority,
            "human_review_status": analysis.human_review_status,
            "human_review_required": bool(
                analysis.human_review_status == "NEEDS_REVIEW"
                or analysis.priority_review_required
            ),
            "sla_status": sla_info.get("sla_status", "On Track"),
        }
        deliveries = self._webhooks.dispatch_event("ticket.created", ticket_id, payload)
        if analysis.suggested_priority in ("High", "Critical"):
            deliveries.extend(
                self._webhooks.dispatch_event("ticket.high_priority", ticket_id, payload)
            )
        if analysis.human_review_status == "NEEDS_REVIEW" or analysis.priority_review_required:
            deliveries.extend(
                self._webhooks.dispatch_event("ticket.needs_review", ticket_id, payload)
            )
        return deliveries

    def _emit_status_changed_webhook(
        self,
        ticket_id: int,
        previous_status: str,
        updated_ticket: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not updated_ticket or previous_status == updated_ticket["ticket_status"]:
            return []
        payload = {
            "ticket_id": ticket_id,
            "external_ticket_id": updated_ticket.get("external_ticket_ref") or None,
            "previous_status": previous_status,
            "ticket_status": updated_ticket["ticket_status"],
            "department": updated_ticket["assigned_department"],
            "suggested_priority": updated_ticket["suggested_priority"],
        }
        return self._webhooks.dispatch_event("ticket.status_changed", ticket_id, payload)

    def create_ticket(
        self,
        message: str,
        progress_callback: Optional[Callable[[str], None]] = None,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        translate_to_english: bool = False,
        external_ticket_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        language_override: Optional[str] = None,
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
        include_explainability: bool = True,
        actor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate, detect language, route models, persist ticket, notify webhooks, and find duplicates."""
        cleaned = validate_ticket_message(message)
        norm_strategy = validate_routing_strategy(routing_strategy)
        clean_ext_id = (external_ticket_id or "").strip()
        if len(clean_ext_id) > 128:
            raise ValueError("external_ticket_id must not exceed 128 characters.")
        clean_meta = _validate_metadata(metadata)
        if progress_callback:
            progress_callback("Detecting language and preparing AI Model Router...")

        sla_targets = self.get_sla_targets()
        unc_thresh, hyp_tmpl = self._active_classification_overrides()
        try:
            analysis: TicketAnalysisResult = self._analyzer.analyze(
                cleaned,
                translate_to_english=translate_to_english,
                language_override=language_override,
                uncertain_score_threshold=unc_thresh,
                hypothesis_template=hyp_tmpl,
                sla_targets=sla_targets,
                similarity_threshold=similarity_threshold,
                routing_strategy=norm_strategy,
                include_explainability=include_explainability,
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

        if analysis.classifier_revision:
            self._store.update_active_resolved_revision(
                "classification", analysis.classifier_revision
            )
        if analysis.sentiment_revision:
            self._store.update_active_resolved_revision(
                "sentiment", analysis.sentiment_revision
            )

        if progress_callback:
            progress_callback("Applying business rules and saving ticket to SQLite...")

        extra_fields: Dict[str, Any] = {}
        if clean_ext_id:
            extra_fields["external_ticket_ref"] = clean_ext_id
        if clean_meta:
            extra_fields["metadata"] = clean_meta
        if actor:
            extra_fields["created_by_actor"] = actor

        ticket_record, event_rows = build_ticket_storage_payload(
            analysis, extra=extra_fields or None
        )
        ticket_id = self._store.insert_ticket(ticket_record)
        for ev in event_rows:
            self._store.log_inference_event(
                ticket_id=ticket_id,
                model_id=ev["model_id"],
                model_revision=ev.get("model_revision", ""),
                task=ev["task"],
                model_loading_time_ms=ev["model_loading_time_ms"],
                inference_time_ms=ev["inference_time_ms"],
                status=ev["status"],
                error_message=ev.get("error_message", ""),
                config_hash=ev.get("config_hash", ""),
                config_snapshot=ev.get("config_snapshot"),
            )

        similar_tickets = self._embed_and_search(
            ticket_id=ticket_id,
            message=analysis.message,
            language_code=analysis.detected_language,
            similarity_threshold=similarity_threshold,
        )

        kb_query = analysis.translated_message or analysis.message
        kb_solutions = self.retrieve_kb_solutions(
            query_text=kb_query,
            predicted_category=analysis.predicted_category,
        )
        stored_ticket = self._store.get_ticket(ticket_id) or {}
        sla_targets = self.get_sla_targets()
        analysis.sla_target_hours = float(
            stored_ticket.get("sla_target_hours")
            or sla_targets.get(analysis.suggested_priority, analysis.sla_target_hours)
        )
        sla_info = evaluate_ticket_sla(stored_ticket, sla_targets=sla_targets) if stored_ticket else {}
        webhook_deliveries = self._emit_created_webhooks(
            ticket_id=ticket_id,
            analysis=analysis,
            sla_info=sla_info,
            external_ticket_id=clean_ext_id,
            metadata=clean_meta,
        )

        return {
            "ticket_id": ticket_id,
            "analysis": analysis,
            "explainability": analysis.explainability,
            "routing_strategy": analysis.routing_strategy,
            "routing_decisions": analysis.routing_decisions,
            "audit_events": self._store.list_ticket_audit_events(ticket_id),
            "similar_tickets": similar_tickets,
            "kb_solutions": kb_solutions,
            "sla": sla_info,
            "webhook_deliveries": webhook_deliveries,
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
        """Return count of tickets lacking up-to-date embeddings in one SQL query."""
        rows = self._store.get_embedding_status_rows()
        stale_count = 0
        for row in rows:
            _, model_id, ver = self._embedding_spec_for_language(
                row.get("detected_language") or "en"
            )
            if row.get("model_id") != model_id or row.get("model_version") != ver:
                stale_count += 1
        return stale_count

    def find_similar_tickets(
        self,
        ticket_id: int,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        limit: int = TOP_SIMILAR_LIMIT,
        auto_backfill: bool = True,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-K semantically similar existing tickets without comparing self."""
        ticket = self._store.get_ticket(ticket_id)
        if not ticket:
            return []

        lang_code = ticket.get("detected_language") or "en"
        _, emb_model_id, emb_ver = self._embedding_spec_for_language(lang_code)
        if auto_backfill:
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
        actor: str = "agent",
    ) -> bool:
        """Record agent confirmation/dismissal of duplicate relation (never deletes tickets)."""
        if status not in DUPLICATE_RELATION_STATUSES:
            raise ValueError(f"Invalid duplicate status: {status}")
        if related_ticket_id is not None and related_ticket_id == ticket_id:
            raise ValueError("A ticket cannot be marked as a duplicate of itself.")
        existing = self._store.get_ticket(ticket_id)
        if not existing:
            return False
        updated = self._store.update_duplicate_relation(ticket_id, status, related_ticket_id)
        if updated:
            self._store.append_ticket_audit_event(
                ticket_id=ticket_id,
                event_type="duplicate_relation_updated",
                actor=actor,
                summary=f"Duplicate status updated to '{status}'"
                + (f" linked to Ticket #{related_ticket_id}" if related_ticket_id else ""),
                previous_state={
                    "duplicate_status": existing.get("duplicate_status") or "UNCHECKED",
                    "duplicate_of_ticket_id": existing.get("duplicate_of_ticket_id"),
                },
                new_state={
                    "duplicate_status": status,
                    "duplicate_of_ticket_id": related_ticket_id,
                },
            )
        return updated

    # --- Knowledge Base Management & Retrieval ---

    def get_kb_security_status(self, auth_token: Optional[str] = None) -> Dict[str, bool]:
        """Report real KB auth state without claiming an unconfigured toggle provides security."""
        auth_configured = is_kb_auth_configured()
        is_public = is_public_deployment()
        authenticated = verify_kb_admin_token(auth_token) if auth_configured else False
        can_edit = authenticated if auth_configured else (not is_public)
        return {
            "auth_configured": auth_configured,
            "is_public": is_public,
            "authenticated": authenticated,
            "can_edit": can_edit,
        }

    def upload_kb_document(
        self,
        filename: str,
        raw_bytes: bytes,
        default_category: str = "General Inquiry",
        is_authorized: bool = True,
        auth_token: Optional[str] = None,
    ) -> List[int]:
        """Parse, chunk, embed, and store TXT/Markdown/CSV KB uploads when authorized."""
        require_kb_write_access(is_authorized=is_authorized, auth_token=auth_token)
        entries = parse_kb_upload(filename, raw_bytes, default_category=default_category)
        return self._kb.index_parsed_entries(entries)

    def list_kb_documents(self) -> List[Dict[str, Any]]:
        """List all indexed Knowledge Base documents."""
        return self._store.list_kb_documents()

    def get_kb_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single Knowledge Base document with raw content."""
        return self._store.get_kb_document(doc_id)

    def get_kb_chunks(self, doc_id: int) -> List[Dict[str, Any]]:
        """Return indexed excerpts for a KB document."""
        return self._store.list_kb_chunks(doc_id=doc_id)

    def delete_kb_document(
        self,
        doc_id: int,
        is_authorized: bool = True,
        auth_token: Optional[str] = None,
    ) -> bool:
        """Delete a KB document and invalidate cached embeddings."""
        require_kb_write_access(is_authorized=is_authorized, auth_token=auth_token)
        deleted = self._store.delete_kb_document(doc_id)
        if deleted:
            self._kb.invalidate_cache()
        return deleted

    def reindex_kb(
        self, is_authorized: bool = True, auth_token: Optional[str] = None
    ) -> int:
        """Re-chunk and re-embed all Knowledge Base documents."""
        require_kb_write_access(is_authorized=is_authorized, auth_token=auth_token)
        return self._kb.reindex_all()

    def retrieve_kb_solutions(
        self,
        query_text: str,
        predicted_category: Optional[str] = None,
        top_k: int = KB_TOP_K,
        min_score: float = KB_MIN_SIMILARITY_THRESHOLD,
        reliable_threshold: float = KB_RELIABLE_THRESHOLD,
    ) -> KBRetrievalResult:
        """Retrieve top KB solutions and optional grounded draft without failing ticket routing."""
        try:
            return self._kb.retrieve(
                query_text=query_text,
                predicted_category=predicted_category,
                top_k=top_k,
                min_score=min_score,
                reliable_threshold=reliable_threshold,
            )
        except Exception as exc:
            return KBRetrievalResult(
                query_text=query_text,
                predicted_category=predicted_category,
                matches=[],
                sufficient_info=False,
                insufficiency_reason=f"Knowledge Base retrieval unavailable: {exc}",
                draft_response="",
                supporting_sources=[],
            )

    def retrieve_kb_for_ticket(self, ticket: Dict[str, Any]) -> KBRetrievalResult:
        """Retrieve KB solutions for an existing stored ticket."""
        query = ticket.get("translated_message") or ticket["original_message"]
        cat = ticket.get("final_category") or ticket.get("predicted_category")
        return self.retrieve_kb_solutions(query_text=query, predicted_category=cat)

    def seed_sample_kb(
        self, is_authorized: bool = True, auth_token: Optional[str] = None
    ) -> List[int]:
        """Seed clearly labeled sample company KB FAQs for demonstration."""
        require_kb_write_access(is_authorized=is_authorized, auth_token=auth_token)
        sample_entries = [
            ParsedKBEntry(
                title="Duplicate Billing Charges Resolution",
                source_filename="billing_faq.md",
                file_type="md",
                category="Billing/Payment",
                raw_content=(
                    "If a customer was billed or charged twice for the same order, verify the duplicate "
                    "transaction IDs. Pending authorization holds drop within 3-5 business days; confirmed "
                    "duplicate captures are refunded in full by Finance within 24 hours."
                ),
                chunks=[
                    "If a customer was billed or charged twice for the same order, verify the duplicate "
                    "transaction IDs. Pending authorization holds drop within 3-5 business days; confirmed "
                    "duplicate captures are refunded in full by Finance within 24 hours."
                ],
            ),
            ParsedKBEntry(
                title="Delayed or Missing Package Escalation",
                source_filename="shipping_sop.md",
                file_type="md",
                category="Delivery/Shipping",
                raw_content=(
                    "When a shipment has passed its estimated delivery date or tracking is stalled for over "
                    "48 hours, Logistics opens a carrier trace and issues a replacement or refund if lost."
                ),
                chunks=[
                    "When a shipment has passed its estimated delivery date or tracking is stalled for over "
                    "48 hours, Logistics opens a carrier trace and issues a replacement or refund if lost."
                ],
            ),
            ParsedKBEntry(
                title="30-Day Return and Refund Policy",
                source_filename="returns_policy.md",
                file_type="md",
                category="Refund/Return",
                raw_content=(
                    "Customers can return items within 30 days of delivery. Damaged or defective items "
                    "qualify for a prepaid return shipping label and full refund to the original payment method."
                ),
                chunks=[
                    "Customers can return items within 30 days of delivery. Damaged or defective items "
                    "qualify for a prepaid return shipping label and full refund to the original payment method."
                ],
            ),
            ParsedKBEntry(
                title="Account Password Reset & Lockout Recovery",
                source_filename="account_access.txt",
                file_type="txt",
                category="Account/Login",
                raw_content=(
                    "Use Forgot Password on the sign-in page; reset links expire after 15 minutes. "
                    "Accounts locked after repeated attempts unlock automatically in 30 minutes or via identity verification."
                ),
                chunks=[
                    "Use Forgot Password on the sign-in page; reset links expire after 15 minutes. "
                    "Accounts locked after repeated attempts unlock automatically in 30 minutes or via identity verification."
                ],
            ),
            ParsedKBEntry(
                title="Application Crash & HTTP 500 Troubleshooting",
                source_filename="tech_support_runbook.md",
                file_type="md",
                category="Technical Issue",
                raw_content=(
                    "For app crashes, login loops, or HTTP 500 errors, capture the app version and OS logs, "
                    "clear browser/app session cache, and escalate persistent failures to Technical Support Engineering."
                ),
                chunks=[
                    "For app crashes, login loops, or HTTP 500 errors, capture the app version and OS logs, "
                    "clear browser/app session cache, and escalate persistent failures to Technical Support Engineering."
                ],
            ),
            ParsedKBEntry(
                title="Support Hours & Standard Plans",
                source_filename="general_faq.txt",
                file_type="txt",
                category="General Inquiry",
                raw_content=(
                    "Customer support operates Monday through Friday, 9 AM to 6 PM local time. "
                    "Standard pricing tiers and annual nonprofit discounts are published on the billing portal."
                ),
                chunks=[
                    "Customer support operates Monday through Friday, 9 AM to 6 PM local time. "
                    "Standard pricing tiers and annual nonprofit discounts are published on the billing portal."
                ],
            ),
        ]
        return self._kb.index_parsed_entries(sample_entries)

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

    def filter_tickets_paginated(
        self,
        search_query: Optional[str] = None,
        category: Optional[str] = None,
        department: Optional[str] = None,
        priority: Optional[str] = None,
        ticket_status: Optional[str] = None,
        human_review_status: Optional[str] = None,
        review_outcome: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Return DB-level LIMIT/OFFSET ticket page and matching total count."""
        return self._store.list_tickets_paginated(
            search_query=search_query,
            category=category,
            department=department,
            priority=priority,
            ticket_status=ticket_status,
            human_review_status=human_review_status,
            review_outcome=review_outcome,
            limit=limit,
            offset=offset,
        )

    def _record_ticket_change_audit_events(
        self,
        ticket_id: int,
        before: Dict[str, Any],
        after: Dict[str, Any],
        actor: str,
        reviewer_notes: str = "",
        review_outcome: Optional[str] = None,
    ) -> None:
        """Append chronological field-level and review audit records without overwriting prior events."""
        prev_cat = before.get("final_category") or before["predicted_category"]
        new_cat = after.get("final_category") or after["predicted_category"]
        if new_cat != prev_cat:
            self._store.append_ticket_audit_event(
                ticket_id=ticket_id,
                event_type="human_correction",
                actor=actor,
                summary=f"Category corrected from '{prev_cat}' to '{new_cat}'",
                previous_state={"final_category": prev_cat},
                new_state={"final_category": new_cat},
                details={"reviewer_notes": reviewer_notes},
            )

        if after["assigned_department"] != before["assigned_department"]:
            self._store.append_ticket_audit_event(
                ticket_id=ticket_id,
                event_type="department_changed",
                actor=actor,
                summary=(
                    f"Department reassigned from '{before['assigned_department']}' "
                    f"to '{after['assigned_department']}'"
                ),
                previous_state={"assigned_department": before["assigned_department"]},
                new_state={"assigned_department": after["assigned_department"]},
            )

        if after["suggested_priority"] != before["suggested_priority"]:
            self._store.append_ticket_audit_event(
                ticket_id=ticket_id,
                event_type="priority_changed",
                actor=actor,
                summary=(
                    f"Priority changed from '{before['suggested_priority']}' "
                    f"to '{after['suggested_priority']}'"
                ),
                previous_state={
                    "suggested_priority": before["suggested_priority"],
                    "sla_deadline_at": before.get("sla_deadline_at"),
                },
                new_state={
                    "suggested_priority": after["suggested_priority"],
                    "sla_deadline_at": after.get("sla_deadline_at"),
                },
            )

        if after["ticket_status"] != before["ticket_status"]:
            self._store.append_ticket_audit_event(
                ticket_id=ticket_id,
                event_type="status_changed",
                actor=actor,
                summary=(
                    f"Ticket status changed from '{before['ticket_status']}' "
                    f"to '{after['ticket_status']}'"
                ),
                previous_state={"ticket_status": before["ticket_status"]},
                new_state={"ticket_status": after["ticket_status"]},
            )

        prev_esc = before.get("escalation_status") or "None"
        new_esc = after.get("escalation_status") or "None"
        if new_esc != prev_esc:
            self._store.append_ticket_audit_event(
                ticket_id=ticket_id,
                event_type="escalation_changed",
                actor=actor,
                summary=f"Escalation status updated from '{prev_esc}' to '{new_esc}'",
                previous_state={"escalation_status": prev_esc},
                new_state={"escalation_status": new_esc},
            )

        if not before.get("responded_at") and after.get("responded_at"):
            self._store.append_ticket_audit_event(
                ticket_id=ticket_id,
                event_type="response_recorded",
                actor=actor,
                summary="Initial agent response recorded for SLA tracking",
                previous_state={"responded_at": None},
                new_state={"responded_at": after["responded_at"]},
            )

        if review_outcome is not None:
            self._store.append_ticket_audit_event(
                ticket_id=ticket_id,
                event_type="review_decision",
                actor=actor,
                summary=f"Review decision recorded: {review_outcome} ({after['human_review_status']})",
                previous_state={
                    "human_review_status": before.get("human_review_status"),
                    "review_outcome": before.get("review_outcome") or "PENDING",
                },
                new_state={
                    "human_review_status": after.get("human_review_status"),
                    "review_outcome": review_outcome,
                    "final_category": new_cat,
                    "assigned_department": after["assigned_department"],
                    "suggested_priority": after["suggested_priority"],
                },
                details={
                    "reviewer_notes": reviewer_notes,
                    "original_ai": {
                        "predicted_category": before["predicted_category"],
                        "original_department": before.get("original_department")
                        or before["assigned_department"],
                        "original_priority": before.get("original_priority")
                        or before["suggested_priority"],
                    },
                },
            )
        elif after.get("human_review_status") != before.get("human_review_status"):
            self._store.append_ticket_audit_event(
                ticket_id=ticket_id,
                event_type="review_status_changed",
                actor=actor,
                summary=(
                    f"Human review status updated from '{before.get('human_review_status')}' "
                    f"to '{after.get('human_review_status')}'"
                ),
                previous_state={"human_review_status": before.get("human_review_status")},
                new_state={"human_review_status": after.get("human_review_status")},
            )

    def get_ticket_audit_trail(self, ticket_id: int) -> List[Dict[str, Any]]:
        """Return chronological append-only audit trail events for a ticket."""
        return self._store.list_ticket_audit_events(ticket_id)

    def get_ticket_explainability(self, ticket_id: int) -> Dict[str, Any]:
        """Return stored model explanation or build a truthful review/confidence view if deferred."""
        ticket = self._store.get_ticket(ticket_id)
        if not ticket:
            return {}
        stored = json.loads(ticket.get("explainability_json") or "{}")
        if stored:
            return stored

        alts = json.loads(ticket.get("alternative_scores_json") or "[]")
        all_scores = [(ticket["predicted_category"], float(ticket["category_model_score"]))] + [
            (item["category"], float(item["model_score"])) for item in alts
        ]
        sent_scores = json.loads(ticket.get("sentiment_scores_json") or "{}")
        model_ids = json.loads(ticket.get("model_ids") or "{}")
        return generate_classification_explanation(
            router=self._analyzer._router,
            message=ticket["original_message"],
            predicted_category=ticket["predicted_category"],
            category_model_score=float(ticket["category_model_score"]),
            alternative_categories=alts,
            all_scores=all_scores,
            sentiment=ticket["sentiment"],
            sentiment_model_score=float(ticket["sentiment_model_score"]),
            sentiment_scores=sent_scores,
            human_review_status=ticket["human_review_status"],
            review_reason=ticket.get("review_reason") or "",
            priority=ticket.get("original_priority") or ticket["suggested_priority"],
            priority_review_required=bool(ticket.get("priority_review_required")),
            priority_review_reason="",
            classifier_model_id=model_ids.get("classification", CLASSIFIER_MODEL_ID),
            language_code=ticket.get("detected_language") or "en",
            run_occlusion=False,
        )

    def explain_ticket_with_attribution(
        self, ticket_id: int, actor: str = "agent"
    ) -> Dict[str, Any]:
        """Run on-demand model-native span occlusion for a stored ticket and log an audit event."""
        ticket = self._store.get_ticket(ticket_id)
        if not ticket:
            raise ValueError(f"Ticket #{ticket_id} not found.")
        alts = json.loads(ticket.get("alternative_scores_json") or "[]")
        all_scores = [(ticket["predicted_category"], float(ticket["category_model_score"]))] + [
            (item["category"], float(item["model_score"])) for item in alts
        ]
        sent_scores = json.loads(ticket.get("sentiment_scores_json") or "{}")
        model_ids = json.loads(ticket.get("model_ids") or "{}")
        unc_thresh, hyp_tmpl = self._active_classification_overrides()
        expl = generate_classification_explanation(
            router=self._analyzer._router,
            message=ticket["original_message"],
            predicted_category=ticket["predicted_category"],
            category_model_score=float(ticket["category_model_score"]),
            alternative_categories=alts,
            all_scores=all_scores,
            sentiment=ticket["sentiment"],
            sentiment_model_score=float(ticket["sentiment_model_score"]),
            sentiment_scores=sent_scores,
            human_review_status=ticket["human_review_status"],
            review_reason=ticket.get("review_reason") or "",
            priority=ticket.get("original_priority") or ticket["suggested_priority"],
            priority_review_required=bool(ticket.get("priority_review_required")),
            priority_review_reason="",
            classifier_model_id=model_ids.get("classification", CLASSIFIER_MODEL_ID),
            language_code=ticket.get("detected_language") or "en",
            uncertain_score_threshold=unc_thresh,
            hypothesis_template=hyp_tmpl,
            run_occlusion=True,
        )
        self._store.set_ticket_explainability(ticket_id, expl)
        self._store.append_ticket_audit_event(
            ticket_id=ticket_id,
            event_type="explainability_generated",
            actor=actor,
            summary="Model-native span occlusion attribution computed",
            details={
                "attribution_status": expl.get("attribution_status", ""),
                "supporting_spans_count": len(expl.get("supporting_spans", [])),
                "model_id": expl.get("model_id", ""),
            },
        )
        return expl

    def submit_human_review(
        self,
        ticket_id: int,
        final_category: Optional[str] = None,
        final_department: Optional[str] = None,
        final_priority: Optional[str] = None,
        ticket_status: Optional[str] = None,
        reviewer_notes: str = "",
        approve_ai: bool = False,
        actor: str = "agent",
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

        prev_status = ticket["ticket_status"]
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
        updated_ticket = self._store.get_ticket(ticket_id) or ticket
        self._record_ticket_change_audit_events(
            ticket_id=ticket_id,
            before=ticket,
            after=updated_ticket,
            actor=actor,
            reviewer_notes=cleaned_notes,
            review_outcome=outcome,
        )
        self._emit_status_changed_webhook(ticket_id, prev_status, updated_ticket)
        return updated_ticket

    def update_ticket_status(
        self, ticket_id: int, status: str, actor: str = "agent"
    ) -> bool:
        """Update ticket status (New, In Progress, Resolved)."""
        if status not in TICKET_STATUSES:
            raise ValueError(f"Invalid ticket status: {status}")
        existing = self._store.get_ticket(ticket_id)
        if not existing:
            return False
        prev_status = existing["ticket_status"]
        changed = self._store.update_ticket_fields(ticket_id, {"ticket_status": status})
        if changed:
            updated_ticket = self._store.get_ticket(ticket_id) or existing
            self._record_ticket_change_audit_events(
                ticket_id=ticket_id, before=existing, after=updated_ticket, actor=actor
            )
            self._emit_status_changed_webhook(
                ticket_id, prev_status, updated_ticket
            )
        return changed

    def patch_ticket(
        self,
        ticket_id: int,
        ticket_status: Optional[str] = None,
        assigned_department: Optional[str] = None,
        suggested_priority: Optional[str] = None,
        final_category: Optional[str] = None,
        human_review_status: Optional[str] = None,
        escalation_status: Optional[str] = None,
        reviewer_notes: Optional[str] = None,
        approve_ai: bool = False,
        actor: str = "system:rest_api",
    ) -> Optional[Dict[str, Any]]:
        """Validate and apply partial ticket updates safely via REST API."""
        existing = self._store.get_ticket(ticket_id)
        if not existing:
            return None

        valid_depts = set(DEPARTMENT_MAP.values())
        if ticket_status is not None and ticket_status not in TICKET_STATUSES:
            raise ValueError(f"Invalid ticket_status: {ticket_status}")
        if assigned_department is not None and assigned_department not in valid_depts:
            raise ValueError(f"Invalid assigned_department: {assigned_department}")
        if suggested_priority is not None and suggested_priority not in PRIORITY_LEVELS:
            raise ValueError(f"Invalid suggested_priority: {suggested_priority}")
        if final_category is not None and final_category not in ALL_CATEGORIES:
            raise ValueError(f"Invalid final_category: {final_category}")
        if human_review_status is not None and human_review_status not in HUMAN_REVIEW_STATUSES:
            raise ValueError(f"Invalid human_review_status: {human_review_status}")
        if escalation_status is not None and escalation_status not in ESCALATION_STATUSES:
            raise ValueError(f"Invalid escalation_status: {escalation_status}")

        if approve_ai or reviewer_notes is not None or final_category is not None:
            updated = self.submit_human_review(
                ticket_id=ticket_id,
                final_category=final_category,
                final_department=assigned_department,
                final_priority=suggested_priority,
                ticket_status=ticket_status,
                reviewer_notes=reviewer_notes or existing.get("reviewer_notes", ""),
                approve_ai=approve_ai,
                actor=actor,
            )
            if escalation_status is not None:
                self.escalate_ticket(
                    ticket_id, escalation_status=escalation_status, actor=actor
                )
                updated = self._store.get_ticket(ticket_id) or updated
            return updated

        updates: Dict[str, Any] = {}
        if ticket_status is not None:
            updates["ticket_status"] = ticket_status
        if assigned_department is not None:
            updates["assigned_department"] = assigned_department
        if suggested_priority is not None:
            updates["suggested_priority"] = suggested_priority
        if human_review_status is not None:
            updates["human_review_status"] = human_review_status
        if escalation_status is not None:
            updates["escalation_status"] = escalation_status

        if not updates:
            return existing

        prev_status = existing["ticket_status"]
        self._store.update_ticket_fields(ticket_id, updates)
        updated_ticket = self._store.get_ticket(ticket_id) or existing
        self._record_ticket_change_audit_events(
            ticket_id=ticket_id, before=existing, after=updated_ticket, actor=actor
        )
        self._emit_status_changed_webhook(ticket_id, prev_status, updated_ticket)
        return updated_ticket

    def update_department(
        self, ticket_id: int, department: str, actor: str = "agent"
    ) -> bool:
        """Update assigned department without overwriting original_department."""
        existing = self._store.get_ticket(ticket_id)
        if not existing:
            return False
        changed = self._store.update_ticket_fields(
            ticket_id, {"assigned_department": department}
        )
        if changed:
            after = self._store.get_ticket(ticket_id) or existing
            self._record_ticket_change_audit_events(
                ticket_id=ticket_id, before=existing, after=after, actor=actor
            )
        return changed

    def update_priority(
        self, ticket_id: int, priority: str, actor: str = "agent"
    ) -> bool:
        """Update suggested priority without overwriting original_priority."""
        existing = self._store.get_ticket(ticket_id)
        if not existing:
            return False
        changed = self._store.update_ticket_fields(
            ticket_id, {"suggested_priority": priority}
        )
        if changed:
            after = self._store.get_ticket(ticket_id) or existing
            self._record_ticket_change_audit_events(
                ticket_id=ticket_id, before=existing, after=after, actor=actor
            )
        return changed

    def get_sla_targets(self) -> Dict[str, float]:
        """Return configured SLA response-time targets in hours."""
        return self._store.get_sla_targets()

    def update_sla_targets(self, targets: Dict[str, float]) -> Dict[str, float]:
        """Persist configurable SLA target hours per priority level."""
        return self._store.set_sla_targets(targets)

    def get_ticket_sla(
        self,
        ticket: Dict[str, Any],
        now: Optional[datetime] = None,
        sla_targets: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Evaluate real-time SLA status and countdown for a stored ticket."""
        targets = sla_targets if sla_targets is not None else self.get_sla_targets()
        return evaluate_ticket_sla(ticket, sla_targets=targets, now=now)

    def get_sla_dashboard_metrics(
        self,
        now: Optional[datetime] = None,
        tickets: Optional[List[Dict[str, Any]]] = None,
        sla_targets: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Compute SLA approaching, overdue, critical, awaiting-response, and department metrics."""
        ticket_rows = tickets if tickets is not None else self._store.list_tickets()
        targets = sla_targets if sla_targets is not None else self.get_sla_targets()
        return compute_sla_dashboard_metrics(
            ticket_rows,
            sla_targets=targets,
            now=now,
        )

    def get_overview_dashboard_data(
        self, now: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """Load tickets and SLA targets once per render to power Overview analytics cleanly."""
        tickets = self._store.list_tickets()
        sla_targets = self.get_sla_targets()
        return {
            "sla_targets": sla_targets,
            "sla_metrics": self.get_sla_dashboard_metrics(
                now=now, tickets=tickets, sla_targets=sla_targets
            ),
            "review_analytics": self.get_review_analytics(tickets=tickets),
        }

    def mark_ticket_responded(
        self, ticket_id: int, ticket_status: str = "In Progress", actor: str = "agent"
    ) -> bool:
        """Stamp first response timestamp so the ticket leaves awaiting-response state."""
        existing = self._store.get_ticket(ticket_id)
        if not existing:
            return False
        prev_status = existing["ticket_status"]
        now_str = format_utc_timestamp(datetime.now(timezone.utc))
        changed = self._store.update_ticket_fields(
            ticket_id,
            {"responded_at": now_str, "ticket_status": ticket_status},
        )
        if changed:
            updated_ticket = self._store.get_ticket(ticket_id) or existing
            self._record_ticket_change_audit_events(
                ticket_id=ticket_id, before=existing, after=updated_ticket, actor=actor
            )
            self._emit_status_changed_webhook(
                ticket_id, prev_status, updated_ticket
            )
        return changed

    def list_webhook_deliveries(
        self, ticket_id: Optional[int] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """List outgoing webhook delivery logs recorded in SQLite."""
        return self._store.list_webhook_deliveries(ticket_id=ticket_id, limit=limit)

    def get_health_status(self) -> Dict[str, Any]:
        """Return live DB connectivity, registered model counts, and ticket count."""
        db_ok = self._store.ping()
        models = self.get_registered_models(include_experimental=False)
        loaded_count = sum(1 for m in models if m["status"] == "Loaded")
        return {
            "status": "healthy" if db_ok else "degraded",
            "database": "connected" if db_ok else "unavailable",
            "loaded_models": loaded_count,
            "total_registered_models": len(models),
            "tickets_count": len(self._store.list_tickets()),
            "cuda_available": self._manager.is_cuda_available(),
        }

    def escalate_ticket(
        self, ticket_id: int, escalation_status: str = "Escalated", actor: str = "agent"
    ) -> bool:
        """Update a ticket's SLA escalation status safely."""
        if escalation_status not in ESCALATION_STATUSES:
            raise ValueError(f"Invalid escalation status: {escalation_status}")
        existing = self._store.get_ticket(ticket_id)
        if not existing:
            return False
        changed = self._store.update_ticket_fields(
            ticket_id, {"escalation_status": escalation_status}
        )
        if changed:
            after = self._store.get_ticket(ticket_id) or existing
            self._record_ticket_change_audit_events(
                ticket_id=ticket_id, before=existing, after=after, actor=actor
            )
        return changed

    def update_human_review_status(
        self, ticket_id: int, review_status: str, actor: str = "agent"
    ) -> bool:
        """Update human review status."""
        existing = self._store.get_ticket(ticket_id)
        if not existing:
            return False
        changed = self._store.update_ticket_fields(
            ticket_id, {"human_review_status": review_status}
        )
        if changed:
            after = self._store.get_ticket(ticket_id) or existing
            self._record_ticket_change_audit_events(
                ticket_id=ticket_id, before=existing, after=after, actor=actor
            )
        return changed

    def get_registered_models(self, include_experimental: bool = False) -> List[Dict[str, Any]]:
        """Return live state for registered models in ModelManager."""
        return self._manager.list_models(include_experimental=include_experimental)

    def ensure_model_lab_presets(self) -> List[Dict[str, Any]]:
        """Ensure baseline Model Lab candidates exist alongside production models."""
        ensure_lab_presets(self._manager)
        return self._manager.list_models(include_experimental=True)

    def register_lab_model(
        self,
        model_id: str,
        task: str,
        validate_now: bool = False,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Dynamically register (and optionally validate/load) a Hugging Face model for Model Lab."""
        entry = self._manager.register_experimental_model(
            model_id=model_id,
            task=task,
            display_name=display_name,
            description=description,
        )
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

    # --- Hugging Face Model Explorer ---

    def discover_hub_models(
        self,
        search: str = "",
        task_filter: str = "All",
        size_filter: str = "Any",
        language_filter: str = "Any",
        license_filter: str = "Any",
        min_downloads: int = 0,
        framework_filter: str = "Any",
        sort: str = "downloads",
        limit: int = 20,
    ) -> Dict[str, Any]:
        """Discover public Hugging Face Hub models with filters and TTL metadata caching."""
        return self._hub_explorer.discover_models(
            search=search,
            task_filter=task_filter,
            size_filter=size_filter,
            language_filter=language_filter,
            license_filter=license_filter,
            min_downloads=min_downloads,
            framework_filter=framework_filter,
            sort=sort,
            limit=limit,
        )

    def get_hub_model_details(self, model_id: str) -> Dict[str, Any]:
        """Inspect Hub model metadata, architecture allowlist, and resource needs without downloading weights."""
        return self._hub_explorer.get_model_details(model_id, manager=self._manager)

    def clear_hub_explorer_cache(self) -> None:
        """Clear cached Hugging Face Hub metadata queries."""
        self._hub_explorer.clear_cache()

    def check_hub_model_compatibility(
        self,
        model_id: str,
        task: str,
        device_preference: str = "cpu",
        confirmed_download: bool = False,
    ) -> Dict[str, Any]:
        """Verify safety, architecture support, download confirmation, and task schema compatibility."""
        self._manager.validate_model_spec(model_id, task)
        meta: Dict[str, Any] = {}
        try:
            meta = self.get_hub_model_details(model_id)
        except Exception:
            meta = {}
        if meta.get("safety_block_reason"):
            raise ValueError(str(meta["safety_block_reason"]))

        cfg_dict = {"architectures": meta.get("architectures", [])}
        if meta.get("has_remote_code"):
            cfg_dict["auto_map"] = {"blocked": True}

        already_cached = self._manager.is_model_cached_locally(model_id)
        if not already_cached and not confirmed_download:
            size_hint = (
                f" (~{meta['size_mb']:.1f} MB weights)" if meta.get("size_mb") is not None else ""
            )
            raise ValueError(
                f"Explicit confirmation required before downloading '{model_id}'{size_hint}."
            )

        self._manager.check_experimental_resources(model_id)
        _, arch_msg = self._manager.check_architecture_and_safety(
            model_id, task, config_dict=cfg_dict or None
        )
        entry = self._manager.register_experimental_model(model_id=model_id, task=task)
        self._manager.validate_model_compatibility(entry.key, device_preference=device_preference)
        return {
            "compatible": True,
            "model_key": entry.key,
            "model_id": entry.model_id,
            "task": entry.task,
            "device": entry.device,
            "load_time_ms": round(float(entry.load_time_ms or 0.0), 2),
            "weights_memory_mb": (
                round(float(entry.weights_memory_mb), 1)
                if entry.weights_memory_mb is not None
                else None
            ),
            "architecture_note": arch_msg,
        }

    def run_hub_controlled_inference_test(
        self,
        model_id: str,
        task: str,
        sample_text: str = "",
        device_preference: str = "cpu",
        confirmed_download: bool = False,
    ) -> Dict[str, Any]:
        """Run one bounded controlled inference test after safety and download confirmation checks."""
        meta: Dict[str, Any] = {}
        try:
            meta = self.get_hub_model_details(model_id)
        except Exception:
            meta = {}
        return run_controlled_explorer_inference(
            manager=self._manager,
            model_id=model_id,
            swapdel_task=task,
            sample_text=sample_text,
            device_preference=device_preference,
            confirmed_download=confirmed_download,
            metadata=meta,
        )

    # --- AI Model Playground (Independent of Customer Support Workflows) ---

    def run_playground_model(
        self,
        model_key: str,
        text: str,
        params: Optional[Dict[str, Any]] = None,
        device_preference: str = "cpu",
    ) -> Dict[str, Any]:
        """Run isolated model inference in the Playground without touching tickets or production routing."""
        return run_playground_inference(
            manager=self._manager,
            model_key=model_key,
            text=text,
            params=params,
            device_preference=device_preference,
        )

    def compare_playground_models(
        self,
        model_key_a: str,
        model_key_b: str,
        text: str,
        params: Optional[Dict[str, Any]] = None,
        device_preference: str = "cpu",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Run identical Playground input through two compatible models side by side."""
        return run_playground_comparison(
            manager=self._manager,
            model_key_a=model_key_a,
            model_key_b=model_key_b,
            text=text,
            params=params,
            device_preference=device_preference,
        )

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
        """Warm up / load a specific model into memory and persist its immutable revision."""
        entry = self._manager.load_model(key)
        if getattr(entry, "resolved_revision", ""):
            self._store.update_active_resolved_revision(key, entry.resolved_revision)
        return {
            "key": entry.key,
            "model_id": entry.model_id,
            "requested_revision": getattr(entry, "requested_revision", "main"),
            "resolved_revision": getattr(entry, "resolved_revision", ""),
            "device": entry.device,
            "load_time_ms": entry.load_time_ms,
        }

    # --- Advanced Model Versioning & Regression Gate ---

    def list_model_versions(
        self, model_key: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List active, candidate, archived, and rejected model versions from SQLite."""
        return self._store.list_model_versions(model_key=model_key)

    def register_candidate_version(
        self,
        model_key: str,
        model_id: str,
        revision: str = "main",
        version_label: str = "",
        uncertain_score_threshold: Optional[float] = None,
        hypothesis_template: Optional[str] = None,
        regression_report_id: Optional[int] = None,
    ) -> int:
        """Register a candidate configuration without automatically changing the active model."""
        active_models = {m["key"]: m for m in self._manager.list_models(include_experimental=False)}
        if model_key not in active_models:
            raise KeyError(f"Unknown production model slot '{model_key}'.")

        task = active_models[model_key]["task"]
        cleaned_id = self._manager.validate_model_spec(model_id, task)
        self._manager.check_experimental_resources(cleaned_id)
        req_rev = (revision or "main").strip() or "main"
        res_rev = resolve_hf_commit_revision(cleaned_id, req_rev)

        snap, cfg_hash = build_inference_config_snapshot(
            language_code="en",
            model_revisions={
                model_key: {
                    "model_id": cleaned_id,
                    "requested_revision": req_rev,
                    "resolved_revision": res_rev,
                }
            },
            sla_targets=self.get_sla_targets(),
            uncertain_score_threshold=uncertain_score_threshold,
            **({"hypothesis_template": hypothesis_template} if hypothesis_template else {}),
        )
        label = version_label.strip() or f"cand-{cleaned_id.split('/')[-1]}-{res_rev[:7]}"
        return self._store.create_model_version(
            model_key=model_key,
            version_label=label,
            model_id=cleaned_id,
            requested_revision=req_rev,
            resolved_revision=res_rev,
            task=task,
            config_snapshot=snap,
            config_hash=cfg_hash,
            status="CANDIDATE",
            regression_report_id=regression_report_id,
        )

    def run_regression_evaluation(
        self,
        baseline_spec: ModelConfigSpec,
        candidate_spec: ModelConfigSpec,
        dataset: List[Any],
        dataset_name: str = "Evaluation Dataset",
        device_preference: str = "cpu",
        measure_cold_start: bool = True,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> RegressionEvaluationReport:
        """Compare two configurations, check regressions, persist report, and never auto-promote."""
        return evaluate_model_configurations(
            manager=self._manager,
            baseline_spec=baseline_spec,
            candidate_spec=candidate_spec,
            dataset=dataset,
            dataset_name=dataset_name,
            device_preference=device_preference,
            measure_cold_start=measure_cold_start,
            store=self._store,
            progress_callback=progress_callback,
        )

    def list_regression_reports(self, limit: int = 30) -> List[Dict[str, Any]]:
        """List stored automated regression evaluation reports."""
        return self._store.list_regression_reports(limit=limit)

    def get_regression_report(self, report_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single stored regression evaluation report."""
        return self._store.get_regression_report(report_id)

    def approve_and_promote_version(
        self,
        version_id: int,
        approver: str,
        approval_note: str = "",
        approved: bool = False,
        acknowledge_regression: bool = False,
        regression_report_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Explicit human approval gate to archive current ACTIVE version and promote candidate."""
        if not approved:
            raise PermissionError("Explicit approval (approved=True) is required to promote a model version.")
        clean_approver = (approver or "").strip()
        if not clean_approver:
            raise ValueError("Approver identifier is required for auditability.")

        ver = self._store.get_model_version(version_id)
        if not ver:
            raise ValueError(f"Model version #{version_id} not found.")

        rep_id = regression_report_id if regression_report_id is not None else ver.get("regression_report_id")
        if rep_id is not None:
            report = self._store.get_regression_report(int(rep_id))
            if report and int(report.get("has_regression") or 0) == 1 and not acknowledge_regression:
                raise ValueError(
                    "Regression warning detected in evaluation report: acknowledge_regression=True "
                    "is required before promoting a lower-scoring or slower version."
                )

        promoted = self._store.promote_model_version(
            version_id=version_id,
            approved_by=clean_approver,
            approval_note=approval_note.strip(),
            regression_report_id=rep_id,
        )
        if hasattr(self._manager, "set_active_model_version"):
            self._manager.set_active_model_version(
                key=promoted["model_key"],
                model_id=promoted["model_id"],
                requested_revision=promoted["requested_revision"],
                resolved_revision=promoted.get("resolved_revision", ""),
                version_label=promoted["version_label"],
            )
        return promoted

    def reject_candidate_version(
        self, version_id: int, rejected_by: str, reason: str = ""
    ) -> bool:
        """Mark a candidate model version rejected cleanly without affecting production."""
        clean_user = (rejected_by or "").strip()
        if not clean_user:
            raise ValueError("Reviewer name is required.")
        return self._store.reject_model_version(version_id, clean_user, reason.strip())

    def unload_registered_model(self, key: str) -> None:
        """Unload a specific model from cache."""
        self._manager.unload_model(key)

    def clear_model_cache(self) -> None:
        """Clear all cached model pipelines."""
        self._manager.clear_cache()

    def list_inference_events(
        self, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Return stored inference events, optionally bounded by limit."""
        return self._store.list_inference_events(limit=limit)

    def get_inference_event_stats(self) -> Dict[str, Any]:
        """Return SQL-aggregated inference counts and latencies across all logs."""
        return self._store.get_inference_event_stats()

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

    def get_review_analytics(
        self, tickets: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Compute human-in-the-loop feedback metrics strictly from SQLite data."""
        tickets = tickets if tickets is not None else self._store.list_tickets()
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

    # --- Bulk CSV Upload & Batch Processing ---

    def inspect_bulk_csv(self, filename: str, raw_bytes: bytes) -> BulkCSVSpec:
        """Validate uploaded CSV structure, columns, size, and row limits."""
        return inspect_bulk_csv(filename=filename, raw_bytes=raw_bytes)

    def process_bulk_csv(
        self,
        filename: str,
        raw_bytes: bytes,
        batch_size: int = BULK_DEFAULT_BATCH_SIZE,
        translate_to_english: bool = False,
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
        progress_callback: Optional[Callable[[BulkProgressSnapshot], None]] = None,
    ) -> BulkProcessingResult:
        """Run batched AI triage over CSV rows reusing cached models and atomic transactions."""
        spec = self.inspect_bulk_csv(filename=filename, raw_bytes=raw_bytes)
        return run_bulk_processing(
            spec=spec,
            analyzer=self._analyzer,
            store=self._store,
            batch_size=batch_size,
            translate_to_english=translate_to_english,
            routing_strategy=validate_routing_strategy(routing_strategy),
            progress_callback=progress_callback,
        )

    def list_bulk_batches(self, limit: int = 25) -> List[Dict[str, Any]]:
        """List historical bulk CSV processing runs stored in SQLite."""
        return self._store.list_bulk_batches(limit=limit)

    def submit_bulk_job(
        self,
        filename: str,
        raw_bytes: bytes,
        batch_size: int = BULK_DEFAULT_BATCH_SIZE,
        translate_to_english: bool = False,
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
    ) -> Dict[str, Any]:
        """Queue a validated CSV batch job in the background without blocking callers."""
        return self._bulk_jobs.submit_job(
            filename=filename,
            raw_bytes=raw_bytes,
            batch_size=batch_size,
            translate_to_english=translate_to_english,
            routing_strategy=routing_strategy,
        )

    # --- Dynamic Model Routing Controls & Telemetry ---

    def get_routing_strategies(self) -> Tuple[str, ...]:
        """Return all supported dynamic routing strategies."""
        return ROUTING_STRATEGIES

    def preview_routing_plan(
        self,
        task: str,
        language_code: str = "en",
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
    ) -> Dict[str, Any]:
        """Evaluate candidate models cleanly for a task/language/strategy without executing."""
        return self._analyzer._router.plan_routing(
            task=task,
            language_code=language_code,
            routing_strategy=routing_strategy,
        )

    def list_routing_events(
        self, limit: int = 200, ticket_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """List recorded dynamic routing decisions and fallback events from SQLite."""
        return self._store.list_routing_events(limit=limit, ticket_id=ticket_id)

    def get_routing_dashboard_metrics(self) -> Dict[str, Any]:
        """Aggregate live dynamic routing, latency, fallback, and hardware metrics from SQLite."""
        events = self._store.list_routing_events(limit=500)
        hardware = detect_hardware_context(self._manager)
        runtime_stats = self._store.get_model_runtime_stats()
        benchmark_stats = self._store.get_measured_benchmark_scores()

        total_routed = len(events)
        fallbacks = [ev for ev in events if ev.get("fallback_triggered")]
        latencies = [float(ev.get("inference_time_ms") or 0.0) for ev in events if ev.get("status") == "SUCCESS"]
        avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else None

        strategy_counts: Dict[str, int] = {}
        for ev in events:
            st_name = ev.get("routing_strategy") or DEFAULT_ROUTING_STRATEGY
            strategy_counts[st_name] = strategy_counts.get(st_name, 0) + 1

        top_strategy = (
            max(strategy_counts, key=strategy_counts.get) if strategy_counts else "—"
        )
        return {
            "total_routed": total_routed,
            "fallback_count": len(fallbacks),
            "avg_latency_ms": avg_latency,
            "top_strategy": top_strategy,
            "strategy_counts": strategy_counts,
            "hardware": hardware,
            "runtime_stats": runtime_stats,
            "benchmark_stats": benchmark_stats,
            "events": events,
            "fallback_rows": fallbacks,
        }

    def get_bulk_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return live state and progress counters for a single background bulk job."""
        return self._bulk_jobs.get_job(job_id)

    def list_bulk_jobs(
        self, limit: int = 25, status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List background bulk jobs ordered newest-first."""
        return self._bulk_jobs.list_jobs(limit=limit, status=status)

    def get_bulk_job_details(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return full job progress, processed/failed/skipped rows, and distributions."""
        return self._bulk_jobs.get_job_details(job_id)

    def cancel_bulk_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Cooperatively cancel a queued or running background bulk job."""
        return self._bulk_jobs.cancel_job(job_id)

    def retry_bulk_job_failed_rows(self, job_id: str) -> Dict[str, Any]:
        """Re-enqueue only failed/cancelled rows for a job without duplicating successes."""
        return self._bulk_jobs.retry_failed_rows(job_id)

    def export_bulk_job_csv(self, job_id: str) -> bytes:
        """Export completed predictions for a bulk job as UTF-8 CSV bytes."""
        return self._bulk_jobs.export_job_csv_bytes(job_id)

    def wait_for_bulk_job(
        self, job_id: str, timeout: Optional[float] = 30.0
    ) -> Optional[Dict[str, Any]]:
        """Block until a background bulk job finishes (helper for tests/CLI)."""
        return self._bulk_jobs.wait_for_job(job_id, timeout=timeout)

    def shutdown_bulk_jobs(self, wait: bool = True) -> None:
        """Shut down background bulk worker threads cleanly."""
        self._bulk_jobs.shutdown(wait=wait)
