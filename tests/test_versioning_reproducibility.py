"""Tests for model versioning, immutable revisions, reproducible configs, and regression gating."""

import json

import pytest

from core.model_manager import ModelManager
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from core.versioning import ModelConfigSpec, build_inference_config_snapshot, resolve_hf_commit_revision
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService

_SHA_PROD = "a" * 40
_SHA_CAND = "b" * 40


class _VersioningFakeManager(ModelManager):
    """Deterministic ModelManager supporting pinned revisions and accuracy/latency variations."""

    def __init__(self) -> None:
        super().__init__(allow_cuda=False)
        for item in self._registry.values():
            item.resolved_revision = _SHA_PROD

    def register_experimental_model(
        self,
        model_id: str,
        task: str,
        display_name=None,
        description=None,
        revision: str = "main",
    ):
        entry = super().register_experimental_model(
            model_id=model_id,
            task=task,
            display_name=display_name,
            description=description,
            revision=revision,
        )
        if "weak" in model_id or revision == _SHA_CAND:
            entry.resolved_revision = _SHA_CAND
        else:
            entry.resolved_revision = _SHA_PROD
        return entry

    def load_model(self, key: str, device_preference: str = "auto"):
        entry = self._registry[key]
        if entry.pipeline_obj is None:
            entry.device = "cpu"
            entry.load_time_ms = 5.0
            if not entry.resolved_revision or entry.resolved_revision == "main":
                entry.resolved_revision = _SHA_CAND if "weak" in entry.model_id else _SHA_PROD
            entry.pipeline_obj = lambda text, *a, **kw: self.predict(key, text, **kw)["output"]
        return entry

    def predict(self, key: str, *args, device_preference: str = "auto", **kwargs):
        entry = self.load_model(key, device_preference=device_preference)
        text = str(args[0]).lower()
        rev = entry.resolved_revision or _SHA_PROD

        if entry.task == "sentiment-analysis":
            is_weak = "weak" in entry.model_id or "distilbert" in entry.model_id
            if is_weak:
                # Weak baseline returns NEGATIVE for neutral messages -> causes regression vs baseline
                label = "POSITIVE" if "great" in text else "NEGATIVE"
                inf_ms = 95.0 if "slow" in entry.model_id else 12.0
            else:
                if "great" in text:
                    label = "POSITIVE"
                elif "twice" in text or "broken" in text:
                    label = "NEGATIVE"
                else:
                    label = "NEUTRAL"
                inf_ms = 10.0
            return {
                "output": [{"label": label, "score": 0.91}],
                "model_id": entry.model_id,
                "model_revision": rev,
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": inf_ms,
            }

        if entry.task == "zero-shot-classification":
            score = 0.55 if "ambiguous" in text else 0.88
            return {
                "output": {
                    "labels": [
                        "a billing, payment, or invoice matter",
                        "asking a general question about company policy, pricing, or service options",
                    ],
                    "scores": [score, round(1.0 - score, 4)],
                },
                "model_id": entry.model_id,
                "model_revision": rev,
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 14.0,
            }

        if entry.task == "sentence-embedding":
            return {
                "output": [0.9, 0.1, 0.0, 0.0],
                "model_id": entry.model_id,
                "model_revision": rev,
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 3.0,
            }
        raise KeyError(key)


def test_reproducible_config_snapshots_and_immutable_history(tmp_path):
    db_file = tmp_path / "versioning.db"
    store = SQLiteStore(db_path=db_file)
    mgr = _VersioningFakeManager()
    service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )

    t1 = service.create_ticket("My payment was deducted twice for this order.")
    row1 = store.get_ticket(t1["ticket_id"])
    assert row1 is not None
    revs1 = json.loads(row1["model_revisions_json"])
    cfg1 = json.loads(row1["inference_config_json"])
    assert revs1["classification"]["revision"] == _SHA_PROD
    assert revs1["sentiment"]["revision"] == _SHA_PROD
    assert cfg1["uncertain_score_threshold"] == 0.35
    assert cfg1["sla_targets"]["Critical"] == 1.0
    hash1 = row1["config_hash"]
    assert len(hash1) == 64

    events1 = store.list_inference_events()
    assert any(e["model_revision"] == _SHA_PROD and e["config_hash"] == hash1 for e in events1)

    # Update SLA configuration -> new inferences record new config_hash while historical t1 stays immutable
    service.update_sla_targets({"Critical": 0.5})
    t2 = service.create_ticket("My card was charged twice today!")
    row2 = store.get_ticket(t2["ticket_id"])
    row1_after = store.get_ticket(t1["ticket_id"])
    assert row2["config_hash"] != hash1
    assert json.loads(row2["inference_config_json"])["sla_targets"]["Critical"] == 0.5
    assert row1_after["config_hash"] == hash1
    assert json.loads(row1_after["inference_config_json"])["sla_targets"]["Critical"] == 1.0


def test_configuration_comparison_regression_warnings_and_approval_gate(tmp_path):
    db_file = tmp_path / "regression.db"
    store = SQLiteStore(db_path=db_file)
    mgr = _VersioningFakeManager()
    service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )

    mini_ds = [
        {"id": "1", "text": "Great app experience overall!", "expected_sentiment": "POSITIVE", "expected_category": "General Inquiry"},
        {"id": "2", "text": "I was charged twice on my card.", "expected_sentiment": "NEGATIVE", "expected_category": "Billing/Payment"},
        {"id": "3", "text": "Could you confirm your return window?", "expected_sentiment": "NEUTRAL", "expected_category": "General Inquiry"},
    ]

    # Compare active sentiment model vs worse slow weak candidate -> triggers regression warning + report
    rep = service.run_regression_evaluation(
        baseline_spec=ModelConfigSpec(
            label="Active Production",
            model_id="cardiffnlp/twitter-roberta-base-sentiment-latest",
            task="sentiment-analysis",
            revision=_SHA_PROD,
        ),
        candidate_spec=ModelConfigSpec(
            label="Weak Slow Candidate",
            model_id="org/weak-slow-sentiment",
            task="sentiment-analysis",
            revision=_SHA_CAND,
        ),
        dataset=mini_ds,
        dataset_name="Mini Sentiment Gate",
    )
    assert rep.report_id is not None
    assert rep.auto_promoted is False
    assert rep.requires_human_approval is True
    assert rep.has_regression is True
    assert rep.verdict == "WARN_REGRESSION"
    assert rep.macro_f1_delta < 0
    assert rep.accuracy_delta < 0
    assert any("Macro F1 regression" in w for w in rep.warnings)
    assert any("Latency regression" in w for w in rep.warnings)
    assert "CONFUSION MATRICES" in rep.report_markdown.upper()

    # Active production sentiment model was NOT automatically replaced
    active_before = store.get_active_model_version("sentiment")
    assert active_before is not None
    assert active_before["model_id"] == "cardiffnlp/twitter-roberta-base-sentiment-latest"

    # Register candidate explicitly and verify strict approval gates
    cand_vid = service.register_candidate_version(
        model_key="sentiment",
        model_id="org/weak-slow-sentiment",
        revision=_SHA_CAND,
        version_label="cand-weak-v2",
        regression_report_id=rep.report_id,
    )
    with pytest.raises(PermissionError):
        service.approve_and_promote_version(cand_vid, approver="alice", approved=False)
    with pytest.raises(ValueError, match="acknowledge_regression=True"):
        service.approve_and_promote_version(cand_vid, approver="alice", approved=True, acknowledge_regression=False)

    # Explicit human approval + regression ack promotes candidate & archives old active version forever
    promoted = service.approve_and_promote_version(
        cand_vid,
        approver="alice",
        approval_note="Controlled A/B test",
        approved=True,
        acknowledge_regression=True,
    )
    assert promoted["status"] == "ACTIVE"
    assert promoted["approved_by"] == "alice"

    history = service.list_model_versions("sentiment")
    statuses = {v["version_label"]: v["status"] for v in history}
    assert statuses["v2.0-roberta-3class"] == "ARCHIVED"
    assert statuses["cand-weak-v2"] == "ACTIVE"

    # Fresh TicketService session preserves & activates approved version automatically
    service2 = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=_VersioningFakeManager())),
        store=SQLiteStore(db_path=db_file),
        manager=_VersioningFakeManager(),
    )
    models2 = {m["key"]: m for m in service2.get_registered_models(include_experimental=False)}
    assert models2["sentiment"]["model_id"] == "org/weak-slow-sentiment"
    assert models2["sentiment"]["resolved_revision"] == _SHA_CAND


def test_threshold_config_comparison_changes_confusion_matrix_and_hash(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "thresh_cmp.db")
    mgr = _VersioningFakeManager()
    ds = [
        {"id": "1", "text": "ambiguous billing help", "expected_category": "Billing/Payment", "expected_sentiment": "NEUTRAL"},
        {"id": "2", "text": "clear billing issue", "expected_category": "Billing/Payment", "expected_sentiment": "NEUTRAL"},
    ]
    from core.versioning import evaluate_model_configurations

    rep = evaluate_model_configurations(
        manager=mgr,
        baseline_spec=ModelConfigSpec(
            label="Threshold 0.35",
            model_id="MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
            task="zero-shot-classification",
            revision=_SHA_PROD,
            uncertain_score_threshold=0.35,
        ),
        candidate_spec=ModelConfigSpec(
            label="Threshold 0.75",
            model_id="MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
            task="zero-shot-classification",
            revision=_SHA_PROD,
            uncertain_score_threshold=0.75,
        ),
        dataset=ds,
        dataset_name="Threshold Sensitivity",
        store=store,
    )
    assert rep.baseline.config_hash != rep.candidate.config_hash
    # At 0.75 threshold, score 0.55 drops to Other/Uncertain -> accuracy falls from 1.0 to 0.5 -> regression flagged
    assert rep.baseline.accuracy == pytest.approx(1.0)
    assert rep.candidate.accuracy == pytest.approx(0.5)
    assert rep.has_regression is True


def test_resolve_revision_from_sha_or_cache(monkeypatch):
    sha = "0123456789abcdef0123456789abcdef01234567"
    assert resolve_hf_commit_revision("any/model", sha) == sha

    snap1, h1 = build_inference_config_snapshot(uncertain_score_threshold=0.35)
    snap2, h2 = build_inference_config_snapshot(uncertain_score_threshold=0.50)
    assert h1 != h2
    assert snap1["uncertain_score_threshold"] == 0.35
    assert snap2["uncertain_score_threshold"] == 0.50
