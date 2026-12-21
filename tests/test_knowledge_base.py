"""Unit and integration tests for Phase 14 Knowledge Base Intelligence."""

import math
import pytest

from core.knowledge_base import chunk_text, parse_kb_upload
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _KBFakeManager:
    """Deterministic stub with call counting for KB embedding and ticket pipeline tests."""

    def __init__(self) -> None:
        self.embedding_calls: int = 0
        self.tag: str = "v1"

    def predict(self, key: str, *args, **kwargs):
        if key == "classification":
            return {
                "output": {
                    "labels": [
                        "a billing, payment, or invoice matter",
                        "requesting a product return, refund, or damaged-item reimbursement",
                        "asking a general question about company policy, pricing, or service options",
                    ],
                    "scores": [0.84, 0.10, 0.06],
                },
                "model_id": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                "device": "cpu",
                "load_time_ms": 5.0,
                "inference_time_ms": 5.0,
            }
        if key == "sentiment":
            return {
                "output": [{"label": "negative", "score": 0.78}],
                "model_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                "device": "cpu",
                "load_time_ms": 5.0,
                "inference_time_ms": 3.0,
            }
        if key == "embedding":
            self.embedding_calls += 1
            text = str(args[0]).lower()
            if any(w in text for w in ("billing", "billed twice", "charged twice", "duplicate charge")):
                vec = [0.95, 0.0, 0.0, 0.0, 0.0, 0.0]
            elif any(w in text for w in ("refund", "return", "damaged", "30 days")):
                vec = [0.0, 0.95, 0.0, 0.0, 0.0, 0.0]
            elif any(w in text for w in ("password", "reset", "login", "locked")):
                vec = [0.0, 0.0, 0.95, 0.0, 0.0, 0.0]
            elif "office hours" in text or "support runs" in text:
                vec = [0.0, 0.0, 0.0, 0.95, 0.0, 0.0]
            elif "two-factor" in text or "2fa" in text:
                # Partial match (~0.29 cosine similarity against Account/Password [0,0,0.95,...])
                vec = [0.0, 0.0, 0.29, 0.0, math.sqrt(max(0.0, 1.0 - 0.29**2)), 0.0]
            else:
                # Unrelated topic orthogonal to all seeded KB docs
                vec = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            return {
                "output": vec,
                "model_id": "sentence-transformers/all-MiniLM-L6-v2",
                "device": "cpu",
                "load_time_ms": 2.0,
                "inference_time_ms": 1.0,
            }
        raise KeyError(key)


def _make_service(tmp_path) -> tuple[TicketService, _KBFakeManager]:
    store = SQLiteStore(db_path=tmp_path / "kb_test.db")
    mgr = _KBFakeManager()
    analyzer = TicketAnalyzer(router=ModelRouter(manager=mgr))
    return TicketService(analyzer=analyzer, store=store, manager=mgr), mgr


def test_parse_txt_markdown_and_csv_uploads():
    txt_entries = parse_kb_upload(
        "billing_guide.txt",
        b"Duplicate charges are refunded within 24 hours after verification.",
        default_category="Billing/Payment",
    )
    assert len(txt_entries) == 1
    assert txt_entries[0].file_type == "txt"
    assert txt_entries[0].category == "Billing/Payment"

    md_entries = parse_kb_upload(
        "returns.md",
        b"# 30-Day Return Policy\n\nDamaged goods receive a prepaid shipping label.",
        default_category="Refund/Return",
    )
    assert len(md_entries) == 1
    assert md_entries[0].file_type == "md"
    assert md_entries[0].title == "30-Day Return Policy"
    assert md_entries[0].category == "Refund/Return"

    csv_bytes = (
        b"category,question,answer\n"
        b"Account/Login,Password Reset,Reset links expire after 15 minutes.\n"
        b"Delivery/Shipping,Late Package,Logistics starts a carrier trace after 48 hours.\n"
    )
    csv_entries = parse_kb_upload("faqs.csv", csv_bytes)
    assert len(csv_entries) == 2
    assert csv_entries[0].file_type == "csv"
    assert csv_entries[0].category == "Account/Login"
    assert csv_entries[1].category == "Delivery/Shipping"


def test_parse_rejects_invalid_kb_uploads():
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_kb_upload("manual.pdf", b"%PDF-1.4")

    with pytest.raises(ValueError, match="empty"):
        parse_kb_upload("empty.txt", b"")

    with pytest.raises(ValueError, match="question"):
        parse_kb_upload("bad.csv", b"foo,bar\n1,2\n")


def test_authorization_enforced_for_kb_mutations(tmp_path):
    service, _ = _make_service(tmp_path)
    with pytest.raises(PermissionError):
        service.upload_kb_document("note.txt", b"Policy text.", is_authorized=False)
    with pytest.raises(PermissionError):
        service.delete_kb_document(1, is_authorized=False)
    with pytest.raises(PermissionError):
        service.reindex_kb(is_authorized=False)
    with pytest.raises(PermissionError):
        service.seed_sample_kb(is_authorized=False)


def test_relevant_partial_irrelevant_and_empty_kb_queries(tmp_path):
    service, _ = _make_service(tmp_path)

    empty_res = service.retrieve_kb_solutions("I was charged twice for my order.")
    assert empty_res.matches == []
    assert empty_res.sufficient_info is False
    assert empty_res.draft_response == ""
    assert "empty" in empty_res.insufficiency_reason.lower()

    csv_kb = (
        b"category,question,answer\n"
        b"Billing/Payment,Duplicate Billing Charge,Confirmed duplicate captures are refunded within 24 hours.\n"
        b"Refund/Return,Damaged Item Return Policy,Items may be returned within 30 days for a full refund.\n"
        b"Account/Login,Password Reset Guide,Password reset links expire in 15 minutes.\n"
        b"General Inquiry,Office Hours,Support runs Monday through Friday.\n"
    )
    doc_ids = service.upload_kb_document("kb_faqs.csv", csv_kb, is_authorized=True)
    assert len(doc_ids) == 4

    # Relevant query -> top match is Billing, capped at <= 3, grounded draft with source attribution
    rel = service.retrieve_kb_solutions(
        "My card was billed twice for the same order.",
        predicted_category="Billing/Payment",
    )
    assert 1 <= len(rel.matches) <= 3
    assert rel.matches[0]["category"] == "Billing/Payment"
    assert rel.matches[0]["similarity_score"] >= 0.35
    assert rel.sufficient_info is True
    assert "[Source:" in rel.draft_response
    assert "kb_faqs.csv" in rel.supporting_sources[0]

    # Partially relevant query -> returns match for agent inspection, but blocks automated draft
    partial = service.retrieve_kb_solutions("How do I enable two-factor authentication?")
    assert len(partial.matches) >= 1
    assert partial.sufficient_info is False
    assert partial.draft_response == ""
    assert "threshold" in partial.insufficiency_reason.lower()

    # Irrelevant query -> no matches above minimum threshold, clearly insufficient
    irrel = service.retrieve_kb_solutions("What is the weather forecast tomorrow?")
    assert irrel.matches == []
    assert irrel.sufficient_info is False
    assert irrel.draft_response == ""


def test_embedding_cache_delete_reindex_and_ticket_integration(tmp_path):
    service, mgr = _make_service(tmp_path)
    doc_ids = service.upload_kb_document(
        "billing.md",
        b"# Duplicate Charges\n\nIf you were billed twice, share both transaction IDs for a refund.",
        default_category="Billing/Payment",
    )
    doc_id = doc_ids[0]
    assert service.get_kb_document(doc_id) is not None

    calls_before_query = mgr.embedding_calls
    first = service.retrieve_kb_solutions("billed twice on invoice", predicted_category="Billing/Payment")
    calls_after_first = mgr.embedding_calls
    second = service.retrieve_kb_solutions("billed twice on invoice", predicted_category="Billing/Payment")
    # Repeated identical query reuses cached embedding vector
    assert calls_after_first == calls_before_query + 1
    assert mgr.embedding_calls == calls_after_first
    assert first.matches[0]["excerpt"] == second.matches[0]["excerpt"]

    # Ticket submission integrates KB retrieval cleanly without altering ticket routing
    created = service.create_ticket("My card was charged twice for order 101.")
    assert created["kb_solutions"].sufficient_info is True
    assert created["analysis"].assigned_department == "Finance"

    # Stored ticket KB lookup works on persisted records
    stored_ticket = service.get_ticket(created["ticket_id"])
    assert stored_ticket is not None
    ticket_kb = service.retrieve_kb_for_ticket(stored_ticket)
    assert len(ticket_kb.matches) >= 1

    # Re-index regenerates chunk embeddings
    calls_pre_reindex = mgr.embedding_calls
    reindexed_count = service.reindex_kb(is_authorized=True)
    assert reindexed_count == 1
    assert mgr.embedding_calls > calls_pre_reindex

    # Delete removes document & chunks cleanly
    assert service.delete_kb_document(doc_id, is_authorized=True) is True
    assert service.list_kb_documents() == []
    assert service.get_kb_chunks(doc_id) == []


def test_chunk_text_splits_long_documents():
    long_doc = "\n\n".join(["Paragraph " + ("word " * 40) for _ in range(5)])
    chunks = chunk_text(long_doc, max_chars=250, overlap=30)
    assert len(chunks) >= 3
    assert all(len(c) <= 250 for c in chunks)
