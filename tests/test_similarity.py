"""Unit and integration tests for semantic duplicate ticket detection."""

import pytest

from core.model_router import ModelRouter
from core.similarity import cosine_similarity, rank_similar_tickets
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _SemanticFakeManager:
    """Deterministic embedding/model stub reflecting semantic relationships."""

    def predict(self, key: str, *args, **kwargs):
        if key == "classification":
            return {
                "output": {
                    "labels": [
                        "a billing, payment, or invoice matter",
                        "asking a general question about company policy, pricing, or service options",
                    ],
                    "scores": [0.85, 0.15],
                },
                "model_id": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                "device": "cpu",
                "load_time_ms": 10.0,
                "inference_time_ms": 10.0,
            }
        if key == "sentiment":
            return {
                "output": [{"label": "negative", "score": 0.80}],
                "model_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                "device": "cpu",
                "load_time_ms": 10.0,
                "inference_time_ms": 5.0,
            }
        if key == "embedding":
            text = str(args[0]).lower()
            if "deducted twice" in text or "two charges" in text:
                vec = [0.96, 0.25, 0.0, 0.0]
            elif "vat invoice" in text:
                vec = [0.25, 0.96, 0.0, 0.0]
            elif "support hours" in text:
                vec = [0.0, 0.0, 0.0, 1.0]
            else:
                vec = [0.0, 0.0, 1.0, 0.0]
            return {
                "output": vec,
                "model_id": "sentence-transformers/all-MiniLM-L6-v2",
                "device": "cpu",
                "load_time_ms": 5.0,
                "inference_time_ms": 3.0,
            }
        raise KeyError(key)


def _make_service(tmp_path) -> TicketService:
    store = SQLiteStore(db_path=tmp_path / "dup_test.db")
    mgr = _SemanticFakeManager()
    analyzer = TicketAnalyzer(router=ModelRouter(manager=mgr))
    return TicketService(analyzer=analyzer, store=store, manager=mgr)


def test_empty_ticket_database_returns_no_duplicates(tmp_path):
    svc = _make_service(tmp_path)
    res = svc.create_ticket("My payment was deducted twice.")
    assert res["similar_tickets"] == []
    assert svc.find_similar_tickets(999) == []


def test_exact_paraphrase_related_and_unrelated_matching(tmp_path):
    svc = _make_service(tmp_path)
    t1 = svc.create_ticket("My payment was deducted twice.")["ticket_id"]
    t_rel = svc.create_ticket("Please send me the VAT invoice PDF.")["ticket_id"]
    t_unrel = svc.create_ticket("What are your customer support hours?")["ticket_id"]

    # Exact duplicate matches t1 and excludes itself
    res_exact = svc.create_ticket("My payment was deducted twice.", similarity_threshold=0.50)
    exact_ids = [m["ticket_id"] for m in res_exact["similar_tickets"]]
    assert t1 in exact_ids
    assert res_exact["ticket_id"] not in exact_ids
    assert t_rel not in exact_ids
    assert t_unrel not in exact_ids
    assert res_exact["similar_tickets"][0]["similarity_score"] == pytest.approx(1.0)

    # Paraphrased duplicate matches t1 and exact duplicate
    res_para = svc.create_ticket("I received two charges for one order.", similarity_threshold=0.50)
    para_ids = [m["ticket_id"] for m in res_para["similar_tickets"]]
    assert t1 in para_ids
    assert res_exact["ticket_id"] in para_ids
    assert t_rel not in para_ids
    assert t_unrel not in para_ids


def test_top_five_limit_and_no_self_comparison():
    stored = [
        {
            "ticket_id": idx,
            "original_message": f"Duplicate message {idx}",
            "predicted_category": "Billing/Payment",
            "final_category": "Billing/Payment",
            "assigned_department": "Finance",
            "ticket_status": "New",
            "embedding": [1.0, 0.0],
        }
        for idx in range(1, 9)
    ]
    matches = rank_similar_tickets([1.0, 0.0], stored, exclude_ticket_id=3, threshold=0.5, limit=5)
    assert len(matches) == 5
    assert all(m["ticket_id"] != 3 for m in matches)


def test_embedding_regeneration_when_model_version_changes(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "regen.db")
    mgr = _SemanticFakeManager()
    svc = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )
    tid = svc.create_ticket("My payment was deducted twice.")["ticket_id"]

    # Simulate an older embedding model version stored in SQLite
    store.upsert_ticket_embedding(tid, "sentence-transformers/all-MiniLM-L6-v2", "v1-old", [0.1, 0.2])
    assert svc.count_stale_embeddings() == 1

    regenerated = svc.ensure_all_embeddings()
    assert regenerated == 1
    assert svc.count_stale_embeddings() == 0
    row = store.get_ticket_embedding(tid)
    assert row is not None
    assert row["model_version"] == "v2"


def test_human_duplicate_confirmation_preserves_original_records(tmp_path):
    svc = _make_service(tmp_path)
    t1 = svc.create_ticket("My payment was deducted twice.")["ticket_id"]
    t2 = svc.create_ticket("I received two charges for one order.")["ticket_id"]

    assert svc.confirm_duplicate_relation(t2, t1, "CONFIRMED_DUPLICATE") is True
    assert svc.get_ticket(t1) is not None
    assert svc.get_ticket(t2)["duplicate_status"] == "CONFIRMED_DUPLICATE"
    assert svc.get_ticket(t2)["duplicate_of_ticket_id"] == t1

    with pytest.raises(ValueError):
        svc.confirm_duplicate_relation(t1, t1, "CONFIRMED_DUPLICATE")
