"""Model Lab benchmarking engine for comparing pretrained Hugging Face models."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from config.settings import (
    ALL_CATEGORIES,
    CATEGORY_HYPOTHESES,
    CLASSIFICATION_HYPOTHESIS_TEMPLATE,
    UNCERTAIN_CATEGORY,
    UNCERTAIN_SCORE_THRESHOLD,
)
from core.model_manager import ModelCompatibilityError, ModelManager
from core.model_router import normalize_sentiment_label
from evaluation.dev_dataset import EvalExample
from evaluation.metrics import compute_classification_metrics

SENTIMENT_CLASSES = ["POSITIVE", "NEGATIVE", "NEUTRAL"]

LAB_PRESET_CANDIDATES = [
    {
        "model_id": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "task": "sentiment-analysis",
        "display_name": "DistilBERT SST-2 (Binary Baseline)",
        "description": "Fast 2-class baseline (POSITIVE / NEGATIVE) retained in Lab for comparison.",
    },
    {
        "model_id": "typeform/distilbert-base-uncased-mnli",
        "task": "zero-shot-classification",
        "display_name": "DistilBERT MNLI Zero-Shot",
        "description": "Lightweight DistilBERT NLI checkpoint for zero-shot classification comparison.",
    },
]


@dataclass
class ModelBenchmarkResult:
    """Measured accuracy, latency, and resource telemetry for one model on a dataset."""

    model_key: str
    model_id: str
    display_name: str
    task: str
    device_used: str
    cold_load_ms: float
    cold_inference_ms: float
    warm_avg_latency_ms: float
    warm_p95_latency_ms: float
    cpu_avg_latency_ms: Optional[float]
    gpu_avg_latency_ms: Optional[float]
    weights_memory_mb: Optional[float]
    rss_delta_mb: Optional[float]
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class: Dict[str, Dict[str, float]]
    confusion_matrix: Dict[str, Dict[str, int]]
    labels: List[str]
    predictions: List[Dict[str, Any]]


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def ensure_lab_presets(manager: ModelManager) -> None:
    """Register baseline experimental comparison models lazily without blocking on Hub I/O."""
    reg_fn = getattr(manager, "register_experimental_preset", manager.register_experimental_model)
    for item in LAB_PRESET_CANDIDATES:
        reg_fn(
            model_id=item["model_id"],
            task=item["task"],
            display_name=item["display_name"],
            description=item["description"],
        )


def _predict_single(
    manager: ModelManager,
    key: str,
    task: str,
    text: str,
    device_preference: str,
) -> Dict[str, Any]:
    if task == "sentiment-analysis":
        res = manager.predict(key, text, device_preference=device_preference, top_k=None)
        raw_items = res["output"]
        if raw_items and isinstance(raw_items[0], list):
            raw_items = raw_items[0]
        scores = {
            normalize_sentiment_label(str(item["label"])): float(item["score"])
            for item in raw_items
        }
        predicted = max(scores, key=scores.get)
        return {
            "predicted": predicted,
            "score": scores[predicted],
            "load_time_ms": res["load_time_ms"],
            "inference_time_ms": res["inference_time_ms"],
            "device": res["device"],
        }

    if task == "zero-shot-classification":
        hyps = list(CATEGORY_HYPOTHESES.keys())
        res = manager.predict(
            key,
            text,
            device_preference=device_preference,
            candidate_labels=hyps,
            hypothesis_template=CLASSIFICATION_HYPOTHESIS_TEMPLATE,
            multi_label=False,
        )
        raw = res["output"]
        top_cat = CATEGORY_HYPOTHESES.get(raw["labels"][0], raw["labels"][0])
        top_score = float(raw["scores"][0])
        predicted = UNCERTAIN_CATEGORY if top_score < UNCERTAIN_SCORE_THRESHOLD else top_cat
        return {
            "predicted": predicted,
            "score": top_score,
            "load_time_ms": res["load_time_ms"],
            "inference_time_ms": res["inference_time_ms"],
            "device": res["device"],
        }

    raise ModelCompatibilityError(f"Unsupported benchmark task: {task}")


def benchmark_model(
    manager: ModelManager,
    model_key: str,
    dataset: List[EvalExample],
    task: str,
    device_preference: str = "cpu",
    measure_cold_start: bool = True,
) -> ModelBenchmarkResult:
    """Evaluate a single compatible model across the provided labeled dataset."""
    if not dataset:
        raise ValueError("Evaluation dataset cannot be empty.")

    models_by_key = {m["key"]: m for m in manager.list_models(include_experimental=True)}
    if model_key not in models_by_key:
        raise KeyError(f"Model key '{model_key}' is not registered.")

    meta = models_by_key[model_key]
    if meta["task"] != task:
        raise ModelCompatibilityError(
            f"Model '{meta['model_id']}' has task '{meta['task']}', expected '{task}'."
        )

    if measure_cold_start:
        manager.unload_model(model_key)

    manager.validate_model_compatibility(model_key, device_preference=device_preference)
    loaded_meta = {m["key"]: m for m in manager.list_models(include_experimental=True)}[model_key]
    cold_load_ms = float(loaded_meta["load_time_ms"] or 0.0)

    labels = SENTIMENT_CLASSES if task == "sentiment-analysis" else ALL_CATEGORIES
    expected_field = "expected_sentiment" if task == "sentiment-analysis" else "expected_category"

    y_true: List[str] = []
    y_pred: List[str] = []
    latencies: List[float] = []
    predictions: List[Dict[str, Any]] = []
    device_used = str(loaded_meta["device"])

    for idx, ex in enumerate(dataset):
        out = _predict_single(manager, model_key, task, ex["text"], device_preference)
        expected = ex[expected_field]
        predicted = out["predicted"]
        lat = float(out["inference_time_ms"])
        device_used = str(out["device"])

        y_true.append(expected)
        y_pred.append(predicted)
        latencies.append(lat)
        predictions.append(
            {
                "id": ex["id"],
                "model_id": meta["model_id"],
                "display_name": meta["display_name"],
                "text": ex["text"],
                "expected": expected,
                "predicted": predicted,
                "score": round(float(out["score"]), 4),
                "latency_ms": round(lat, 2),
                "correct": predicted == expected,
                "is_cold_sample": idx == 0 and measure_cold_start,
            }
        )

    cold_inf_ms = latencies[0] if latencies else 0.0
    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    warm_avg = sum(warm_latencies) / len(warm_latencies) if warm_latencies else 0.0
    warm_p95 = _percentile(warm_latencies, 95.0)
    overall_avg = sum(latencies) / len(latencies) if latencies else 0.0

    is_gpu = device_used.startswith("cuda")
    metrics = compute_classification_metrics(y_true, y_pred, labels)

    return ModelBenchmarkResult(
        model_key=model_key,
        model_id=meta["model_id"],
        display_name=meta["display_name"],
        task=task,
        device_used=device_used,
        cold_load_ms=cold_load_ms,
        cold_inference_ms=cold_inf_ms,
        warm_avg_latency_ms=warm_avg,
        warm_p95_latency_ms=warm_p95,
        cpu_avg_latency_ms=None if is_gpu else overall_avg,
        gpu_avg_latency_ms=overall_avg if is_gpu else None,
        weights_memory_mb=loaded_meta.get("weights_memory_mb"),
        rss_delta_mb=loaded_meta.get("rss_delta_mb"),
        accuracy=float(metrics["accuracy"]),
        macro_precision=float(metrics["macro_precision"]),
        macro_recall=float(metrics["macro_recall"]),
        macro_f1=float(metrics["macro_f1"]),
        per_class=metrics["per_class"],  # type: ignore[arg-type]
        confusion_matrix=metrics["confusion_matrix"],  # type: ignore[arg-type]
        labels=labels,
        predictions=predictions,
    )


def compare_models(
    manager: ModelManager,
    model_keys: List[str],
    dataset: List[EvalExample],
    task: str,
    device_preference: str = "cpu",
    measure_cold_start: bool = True,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> List[ModelBenchmarkResult]:
    """Benchmark two or more compatible models on the exact same evaluation dataset."""
    if len(model_keys) < 2:
        raise ValueError("Select at least two compatible models to compare.")

    results: List[ModelBenchmarkResult] = []
    for key in model_keys:
        if progress_callback:
            progress_callback(f"Evaluating `{key}` on {len(dataset)} samples ({device_preference})...")
        results.append(
            benchmark_model(
                manager=manager,
                model_key=key,
                dataset=dataset,
                task=task,
                device_preference=device_preference,
                measure_cold_start=measure_cold_start,
            )
        )
    return results


def summary_dataframe(results: List[ModelBenchmarkResult]) -> pd.DataFrame:
    """Convert benchmark results into a clean summary DataFrame for UI & CSV export."""
    rows = []
    for r in results:
        rows.append(
            {
                "Model": r.display_name,
                "Model ID": r.model_id,
                "Task": r.task,
                "Device": r.device_used,
                "Cold Load (ms)": round(r.cold_load_ms, 1),
                "Cold 1st Inf (ms)": round(r.cold_inference_ms, 1),
                "Warm Avg Inf (ms)": round(r.warm_avg_latency_ms, 1),
                "Warm P95 Inf (ms)": round(r.warm_p95_latency_ms, 1),
                "CPU Avg (ms)": round(r.cpu_avg_latency_ms, 1)
                if r.cpu_avg_latency_ms is not None
                else None,
                "GPU Avg (ms)": round(r.gpu_avg_latency_ms, 1)
                if r.gpu_avg_latency_ms is not None
                else None,
                "Weights Memory (MB)": round(r.weights_memory_mb, 1)
                if r.weights_memory_mb is not None
                else None,
                "GPU Memory (MB)": round(r.rss_delta_mb, 1)
                if r.rss_delta_mb is not None
                else None,
                "Accuracy": round(r.accuracy, 4),
                "Macro Precision": round(r.macro_precision, 4),
                "Macro Recall": round(r.macro_recall, 4),
                "Macro F1": round(r.macro_f1, 4),
            }
        )
    return pd.DataFrame(rows)


def predictions_dataframe(results: List[ModelBenchmarkResult]) -> pd.DataFrame:
    """Flatten per-sample predictions from all evaluated models for inspection & CSV export."""
    rows: List[Dict[str, Any]] = []
    for r in results:
        rows.extend(r.predictions)
    return pd.DataFrame(rows)
