"""Model revision resolution, reproducible inference snapshots, and automated regression gating."""

from dataclasses import dataclass, field
import hashlib
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.settings import (
    ALL_CATEGORIES,
    CATEGORIES,
    CATEGORY_HYPOTHESES,
    CLASSIFICATION_HYPOTHESIS_TEMPLATE,
    EMBEDDING_MODEL_VERSION,
    MULTILINGUAL_UNCERTAIN_SCORE_THRESHOLD,
    REVIEW_MARGIN_THRESHOLD,
    REVIEW_SCORE_THRESHOLD,
    SIMILARITY_THRESHOLD,
    SLA_TARGET_HOURS,
    UNCERTAIN_CATEGORY,
    UNCERTAIN_SCORE_THRESHOLD,
)
from evaluation.metrics import compute_classification_metrics

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SENTIMENT_CLASSES = ["POSITIVE", "NEGATIVE", "NEUTRAL"]


def resolve_hf_commit_revision(
    model_id: str, requested_revision: Optional[str] = "main"
) -> str:
    """Resolve an immutable 40-char Hugging Face commit SHA from cache or Hub without failing offline."""
    req = (requested_revision or "main").strip() or "main"
    if _COMMIT_SHA_RE.match(req):
        return req

    # Inspect local HF cache snapshot directory first (works offline with HF_HUB_OFFLINE=1)
    try:
        from huggingface_hub import try_to_load_from_cache

        cached_cfg = try_to_load_from_cache(model_id, "config.json", revision=req)
        if isinstance(cached_cfg, str) and cached_cfg:
            sha_candidate = os.path.basename(os.path.dirname(cached_cfg))
            if _COMMIT_SHA_RE.match(sha_candidate):
                return sha_candidate
    except Exception:
        pass

    # Query HF Hub metadata cleanly when online
    if os.getenv("HF_HUB_OFFLINE", "").strip() not in ("1", "true", "True"):
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(model_id, revision=req)
            sha = str(getattr(info, "sha", "") or "")
            if _COMMIT_SHA_RE.match(sha):
                return sha
        except Exception:
            pass

    return req


def compute_config_hash(config_payload: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest representing model + threshold config."""
    canonical = json.dumps(config_payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_inference_config_snapshot(
    language_code: str = "en",
    model_revisions: Optional[Dict[str, Dict[str, str]]] = None,
    sla_targets: Optional[Dict[str, float]] = None,
    uncertain_score_threshold: Optional[float] = None,
    review_score_threshold: float = REVIEW_SCORE_THRESHOLD,
    review_margin_threshold: float = REVIEW_MARGIN_THRESHOLD,
    hypothesis_template: str = CLASSIFICATION_HYPOTHESIS_TEMPLATE,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> Tuple[Dict[str, Any], str]:
    """Capture immutable inference configuration and thresholds alongside deterministic config_hash."""
    eff_uncertain = (
        float(uncertain_score_threshold)
        if uncertain_score_threshold is not None
        else float(
            MULTILINGUAL_UNCERTAIN_SCORE_THRESHOLD
            if language_code in ("hi", "mr")
            else UNCERTAIN_SCORE_THRESHOLD
        )
    )
    snapshot: Dict[str, Any] = {
        "language_code": language_code,
        "uncertain_score_threshold": eff_uncertain,
        "review_score_threshold": float(review_score_threshold),
        "review_margin_threshold": float(review_margin_threshold),
        "hypothesis_template": hypothesis_template,
        "candidate_categories": list(CATEGORIES),
        "category_hypotheses": dict(CATEGORY_HYPOTHESES),
        "embedding_model_version": EMBEDDING_MODEL_VERSION,
        "similarity_threshold": float(similarity_threshold),
        "sla_targets": dict(sla_targets or SLA_TARGET_HOURS),
        "model_revisions": dict(model_revisions or {}),
    }
    return snapshot, compute_config_hash(snapshot)


@dataclass(frozen=True)
class ModelConfigSpec:
    """Versioned model + hyperparameter specification for reproducible configuration comparison."""

    label: str
    model_id: str
    task: str
    revision: str = "main"
    version_label: str = ""
    model_key: Optional[str] = None
    uncertain_score_threshold: Optional[float] = None
    review_score_threshold: float = REVIEW_SCORE_THRESHOLD
    review_margin_threshold: float = REVIEW_MARGIN_THRESHOLD
    hypothesis_template: str = CLASSIFICATION_HYPOTHESIS_TEMPLATE


@dataclass
class ConfigEvalSummary:
    """Metrics and immutable identity for one evaluated configuration."""

    label: str
    model_key: str
    model_id: str
    requested_revision: str
    resolved_revision: str
    task: str
    config_snapshot: Dict[str, Any]
    config_hash: str
    device_used: str
    cold_load_ms: float
    avg_latency_ms: float
    p95_latency_ms: float
    weights_memory_mb: Optional[float]
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    confusion_matrix: Dict[str, Dict[str, int]]
    per_class: Dict[str, Dict[str, float]]


@dataclass
class RegressionEvaluationReport:
    """Automated regression comparison result with warnings and human-approval requirement."""

    task: str
    dataset_name: str
    sample_count: int
    baseline: ConfigEvalSummary
    candidate: ConfigEvalSummary
    accuracy_delta: float
    macro_f1_delta: float
    latency_delta_ms: float
    has_regression: bool
    warnings: List[str]
    verdict: str
    report_markdown: str
    report_id: Optional[int] = None
    auto_promoted: bool = False
    requires_human_approval: bool = True


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return float(ordered[idx])


def _evaluate_single_spec(
    manager: Any,
    spec: ModelConfigSpec,
    dataset: List[Dict[str, Any]],
    device_preference: str = "cpu",
    measure_cold_start: bool = True,
) -> ConfigEvalSummary:
    from core.model_lab import _predict_single
    from core.model_router import normalize_sentiment_label

    key = spec.model_key
    if not key:
        entry = manager.register_experimental_model(
            model_id=spec.model_id,
            task=spec.task,
            display_name=spec.label,
            revision=spec.revision,
        )
        key = entry.key

    if measure_cold_start:
        manager.unload_model(key)
    manager.validate_model_compatibility(key, device_preference=device_preference)
    meta = {m["key"]: m for m in manager.list_models(include_experimental=True)}[key]

    labels = _SENTIMENT_CLASSES if spec.task == "sentiment-analysis" else ALL_CATEGORIES
    expected_field = "expected_sentiment" if spec.task == "sentiment-analysis" else "expected_category"

    y_true: List[str] = []
    y_pred: List[str] = []
    latencies: List[float] = []
    device_used = str(meta["device"])

    eff_uncertain = (
        float(spec.uncertain_score_threshold)
        if spec.uncertain_score_threshold is not None
        else float(UNCERTAIN_SCORE_THRESHOLD)
    )
    eff_template = spec.hypothesis_template or CLASSIFICATION_HYPOTHESIS_TEMPLATE

    for ex in dataset:
        if spec.task == "sentiment-analysis":
            out = _predict_single(manager, key, spec.task, ex["text"], device_preference)
            pred = normalize_sentiment_label(out["predicted"])
            lat = float(out["inference_time_ms"])
            device_used = str(out["device"])
        else:
            hyps = list(CATEGORY_HYPOTHESES.keys())
            res = manager.predict(
                key,
                ex["text"],
                device_preference=device_preference,
                candidate_labels=hyps,
                hypothesis_template=eff_template,
                multi_label=False,
            )
            raw = res["output"]
            top_cat = CATEGORY_HYPOTHESES.get(raw["labels"][0], raw["labels"][0])
            top_score = float(raw["scores"][0])
            pred = UNCERTAIN_CATEGORY if top_score < eff_uncertain else top_cat
            lat = float(res["inference_time_ms"])
            device_used = str(res["device"])

        y_true.append(ex[expected_field])
        y_pred.append(pred)
        latencies.append(lat)

    metrics = compute_classification_metrics(y_true, y_pred, labels)
    model_revs = {
        spec.task: {
            "model_id": meta["model_id"],
            "requested_revision": meta.get("requested_revision", spec.revision),
            "resolved_revision": meta.get("resolved_revision", spec.revision),
            "version_label": spec.version_label or meta.get("version_label", ""),
        }
    }
    config_snap, cfg_hash = build_inference_config_snapshot(
        language_code="en",
        model_revisions=model_revs,
        uncertain_score_threshold=eff_uncertain,
        review_score_threshold=spec.review_score_threshold,
        review_margin_threshold=spec.review_margin_threshold,
        hypothesis_template=eff_template,
    )

    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    return ConfigEvalSummary(
        label=spec.label,
        model_key=key,
        model_id=meta["model_id"],
        requested_revision=str(meta.get("requested_revision", spec.revision)),
        resolved_revision=str(meta.get("resolved_revision", spec.revision)),
        task=spec.task,
        config_snapshot=config_snap,
        config_hash=cfg_hash,
        device_used=device_used,
        cold_load_ms=float(meta["load_time_ms"] or 0.0),
        avg_latency_ms=avg_lat,
        p95_latency_ms=_percentile(latencies, 95.0),
        weights_memory_mb=meta.get("weights_memory_mb"),
        accuracy=float(metrics["accuracy"]),
        macro_precision=float(metrics["macro_precision"]),
        macro_recall=float(metrics["macro_recall"]),
        macro_f1=float(metrics["macro_f1"]),
        confusion_matrix=metrics["confusion_matrix"],  # type: ignore[arg-type]
        per_class=metrics["per_class"],  # type: ignore[arg-type]
    )


def _render_confusion_markdown(title: str, matrix: Dict[str, Dict[str, int]]) -> str:
    labels = list(matrix.keys())
    header = "| Actual \\\\ Pred | " + " | ".join(labels) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in labels) + " |"
    rows = [header, sep]
    for actual in labels:
        vals = " | ".join(str(matrix[actual][p]) for p in labels)
        rows.append(f"| {actual} | {vals} |")
    return f"#### {title}\n" + "\n".join(rows)


def _build_regression_markdown(
    task: str,
    dataset_name: str,
    sample_count: int,
    base: ConfigEvalSummary,
    cand: ConfigEvalSummary,
    acc_delta: float,
    f1_delta: float,
    lat_delta: float,
    warnings: List[str],
    verdict: str,
) -> str:
    warn_block = (
        "\n".join(f"- **WARNING:** {w}" for w in warnings)
        if warnings
        else "- No accuracy, Macro F1, or latency regressions detected."
    )
    return (
        f"# Swapdel Model Regression & Reproducibility Report\n\n"
        f"- **Task:** `{task}`\n"
        f"- **Dataset:** {dataset_name} (`n={sample_count}`)\n"
        f"- **Verdict:** `{verdict}`\n"
        f"- **Promotion Policy:** Active production model was **NOT** replaced automatically; explicit human approval is required.\n\n"
        f"## Configuration Comparison\n\n"
        f"| Property | Baseline ({base.label}) | Candidate ({cand.label}) |\n"
        f"| :--- | :--- | :--- |\n"
        f"| Model ID | `{base.model_id}` | `{cand.model_id}` |\n"
        f"| Resolved Revision | `{base.resolved_revision}` | `{cand.resolved_revision}` |\n"
        f"| Config Hash | `{base.config_hash[:12]}` | `{cand.config_hash[:12]}` |\n"
        f"| Uncertain Threshold | `{base.config_snapshot['uncertain_score_threshold']}` | `{cand.config_snapshot['uncertain_score_threshold']}` |\n"
        f"| Hypothesis Template | `{base.config_snapshot['hypothesis_template']}` | `{cand.config_snapshot['hypothesis_template']}` |\n\n"
        f"## Performance Metrics\n\n"
        f"| Metric | Baseline | Candidate | Delta (Cand - Base) |\n"
        f"| :--- | ---: | ---: | ---: |\n"
        f"| Accuracy | {base.accuracy:.4f} | {cand.accuracy:.4f} | {acc_delta:+.4f} |\n"
        f"| Macro F1 | {base.macro_f1:.4f} | {cand.macro_f1:.4f} | {f1_delta:+.4f} |\n"
        f"| Macro Precision | {base.macro_precision:.4f} | {cand.macro_precision:.4f} | {cand.macro_precision - base.macro_precision:+.4f} |\n"
        f"| Macro Recall | {base.macro_recall:.4f} | {cand.macro_recall:.4f} | {cand.macro_recall - base.macro_recall:+.4f} |\n"
        f"| Avg Inference Latency (ms) | {base.avg_latency_ms:.2f} | {cand.avg_latency_ms:.2f} | {lat_delta:+.2f} |\n"
        f"| P95 Inference Latency (ms) | {base.p95_latency_ms:.2f} | {cand.p95_latency_ms:.2f} | {cand.p95_latency_ms - base.p95_latency_ms:+.2f} |\n\n"
        f"## Automated Regression Checks\n{warn_block}\n\n"
        f"## Confusion Matrices\n\n"
        + _render_confusion_markdown(f"Baseline: {base.label}", base.confusion_matrix)
        + "\n\n"
        + _render_confusion_markdown(f"Candidate: {cand.label}", cand.confusion_matrix)
        + "\n"
    )


def evaluate_model_configurations(
    manager: Any,
    baseline_spec: ModelConfigSpec,
    candidate_spec: ModelConfigSpec,
    dataset: List[Dict[str, Any]],
    dataset_name: str = "Evaluation Dataset",
    device_preference: str = "cpu",
    measure_cold_start: bool = True,
    store: Optional[Any] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> RegressionEvaluationReport:
    """Compare two model configurations and generate a persisted regression report without auto-promoting."""
    if baseline_spec.task != candidate_spec.task:
        raise ValueError(
            f"Incompatible comparison tasks: '{baseline_spec.task}' vs '{candidate_spec.task}'."
        )
    if not dataset:
        raise ValueError("Evaluation dataset cannot be empty.")

    if progress_callback:
        progress_callback(f"Evaluating baseline `{baseline_spec.model_id}` ({baseline_spec.label})...")
    base = _evaluate_single_spec(
        manager,
        baseline_spec,
        dataset,
        device_preference=device_preference,
        measure_cold_start=measure_cold_start,
    )

    if progress_callback:
        progress_callback(f"Evaluating candidate `{candidate_spec.model_id}` ({candidate_spec.label})...")
    cand = _evaluate_single_spec(
        manager,
        candidate_spec,
        dataset,
        device_preference=device_preference,
        measure_cold_start=measure_cold_start,
    )

    acc_delta = cand.accuracy - base.accuracy
    f1_delta = cand.macro_f1 - base.macro_f1
    lat_delta = cand.avg_latency_ms - base.avg_latency_ms

    warnings: List[str] = []
    if f1_delta < -1e-6:
        warnings.append(
            f"Macro F1 regression: candidate dropped from {base.macro_f1:.4f} to {cand.macro_f1:.4f} ({f1_delta:+.4f})."
        )
    if acc_delta < -1e-6:
        warnings.append(
            f"Accuracy regression: candidate dropped from {base.accuracy:.4f} to {cand.accuracy:.4f} ({acc_delta:+.4f})."
        )
    if lat_delta > 20.0 and cand.avg_latency_ms >= max(base.avg_latency_ms, 0.01) * 1.25:
        warnings.append(
            f"Latency regression: avg inference increased from {base.avg_latency_ms:.1f} ms to {cand.avg_latency_ms:.1f} ms ({lat_delta:+.1f} ms)."
        )

    has_regression = bool(warnings)
    verdict = "WARN_REGRESSION" if has_regression else "PASS_NO_REGRESSION"
    report_md = _build_regression_markdown(
        task=baseline_spec.task,
        dataset_name=dataset_name,
        sample_count=len(dataset),
        base=base,
        cand=cand,
        acc_delta=acc_delta,
        f1_delta=f1_delta,
        lat_delta=lat_delta,
        warnings=warnings,
        verdict=verdict,
    )

    report = RegressionEvaluationReport(
        task=baseline_spec.task,
        dataset_name=dataset_name,
        sample_count=len(dataset),
        baseline=base,
        candidate=cand,
        accuracy_delta=acc_delta,
        macro_f1_delta=f1_delta,
        latency_delta_ms=lat_delta,
        has_regression=has_regression,
        warnings=warnings,
        verdict=verdict,
        report_markdown=report_md,
        auto_promoted=False,
        requires_human_approval=True,
    )

    if store is not None:
        report.report_id = store.save_regression_report(
            {
                "task": report.task,
                "dataset_name": dataset_name,
                "sample_count": len(dataset),
                "baseline_label": base.label,
                "baseline_model_id": base.model_id,
                "baseline_revision": base.resolved_revision,
                "baseline_config_hash": base.config_hash,
                "candidate_label": cand.label,
                "candidate_model_id": cand.model_id,
                "candidate_revision": cand.resolved_revision,
                "candidate_config_hash": cand.config_hash,
                "accuracy_delta": acc_delta,
                "macro_f1_delta": f1_delta,
                "latency_delta_ms": lat_delta,
                "has_regression": has_regression,
                "warnings": warnings,
                "verdict": verdict,
                "report_markdown": report_md,
                "report_json": {
                    "baseline": {
                        "model_id": base.model_id,
                        "resolved_revision": base.resolved_revision,
                        "config_hash": base.config_hash,
                        "accuracy": base.accuracy,
                        "macro_f1": base.macro_f1,
                        "avg_latency_ms": base.avg_latency_ms,
                        "p95_latency_ms": base.p95_latency_ms,
                        "confusion_matrix": base.confusion_matrix,
                    },
                    "candidate": {
                        "model_id": cand.model_id,
                        "resolved_revision": cand.resolved_revision,
                        "config_hash": cand.config_hash,
                        "accuracy": cand.accuracy,
                        "macro_f1": cand.macro_f1,
                        "avg_latency_ms": cand.avg_latency_ms,
                        "p95_latency_ms": cand.p95_latency_ms,
                        "confusion_matrix": cand.confusion_matrix,
                    },
                },
            }
        )

    return report
