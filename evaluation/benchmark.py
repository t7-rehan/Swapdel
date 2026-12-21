"""Benchmark baseline and upgraded Hugging Face models on DEV_EVAL_DATASET."""

import os
import sys
import time
from typing import List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import pipeline

from config.settings import (
    ALL_CATEGORIES,
    CATEGORIES,
    CATEGORY_HYPOTHESES,
    CLASSIFICATION_HYPOTHESIS_TEMPLATE,
    CLASSIFIER_MODEL_ID,
    SENTIMENT_MODEL_ID,
    UNCERTAIN_CATEGORY,
    UNCERTAIN_SCORE_THRESHOLD,
)
from core.model_router import normalize_sentiment_label
from evaluation.dev_dataset import DEV_EVAL_DATASET
from evaluation.metrics import compute_classification_metrics

SENTIMENT_LABELS = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
BASELINE_SENTIMENT_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"


def benchmark_sentiment_models() -> None:
    """Compare baseline binary SST-2 against 3-class sentiment models on DEV_EVAL_DATASET."""
    candidates = [
        ("Baseline SST-2 (Binary)", BASELINE_SENTIMENT_ID, "sentiment-analysis"),
        ("CardiffNLP RoBERTa (3-Class)", SENTIMENT_MODEL_ID, "sentiment-analysis"),
    ]

    y_true = [ex["expected_sentiment"] for ex in DEV_EVAL_DATASET]
    print("=== SENTIMENT BENCHMARK (DEV_EVAL_DATASET, n=28) ===")

    for name, model_id, task in candidates:
        t_load = time.perf_counter()
        pipe = pipeline(task, model=model_id, device=-1)
        load_ms = (time.perf_counter() - t0_load) * 1000.0 if False else (time.perf_counter() - t_load) * 1000.0

        preds: List[str] = []
        latencies: List[float] = []
        for ex in DEV_EVAL_DATASET:
            t0 = time.perf_counter()
            out = pipe(ex["text"], top_k=None)
            if out and isinstance(out[0], list):
                out = out[0]
            top = max(out, key=lambda item: float(item["score"]))
            preds.append(normalize_sentiment_label(str(top["label"])))
            latencies.append((time.perf_counter() - t0) * 1000.0)

        m = compute_classification_metrics(y_true, preds, SENTIMENT_LABELS)
        print(
            f"\n[{name}] ({model_id})\n"
            f"  Load: {load_ms:.0f} ms | Avg Inf: {sum(latencies)/len(latencies):.1f} ms\n"
            f"  Acc: {m['accuracy']:.3f} ({m['correct']}/{m['total']}) | "
            f"Macro P: {m['macro_precision']:.3f} | Macro R: {m['macro_recall']:.3f} | "
            f"Macro F1: {m['macro_f1']:.3f}\n"
            f"  Per-class F1: "
            + ", ".join(f"{k}={v['f1']:.3f}" for k, v in m["per_class"].items())
        )


def benchmark_ticket_classification() -> None:
    """Compare raw-label baseline vs descriptive hypotheses + Other/Uncertain threshold."""
    y_true = [ex["expected_category"] for ex in DEV_EVAL_DATASET]
    pipe = pipeline("zero-shot-classification", model=CLASSIFIER_MODEL_ID, device=-1)
    print("\n=== TICKET CLASSIFICATION BENCHMARK (DEV_EVAL_DATASET, n=28) ===")

    # Baseline: raw labels
    base_preds: List[str] = []
    base_lat: List[float] = []
    for ex in DEV_EVAL_DATASET:
        t0 = time.perf_counter()
        out = pipe(ex["text"], candidate_labels=CATEGORIES)
        base_lat.append((time.perf_counter() - t0) * 1000.0)
        base_preds.append(out["labels"][0])
    m_base = compute_classification_metrics(y_true, base_preds, ALL_CATEGORIES)
    print(
        f"\n[Baseline Raw Labels]\n"
        f"  Avg Inf: {sum(base_lat)/len(base_lat):.1f} ms | "
        f"Acc: {m_base['accuracy']:.3f} ({m_base['correct']}/{m_base['total']}) | "
        f"Macro F1: {m_base['macro_f1']:.3f}"
    )

    # Upgraded: descriptive hypotheses + Other/Uncertain threshold
    hyps = list(CATEGORY_HYPOTHESES.keys())
    upg_preds: List[str] = []
    upg_lat: List[float] = []
    for ex in DEV_EVAL_DATASET:
        t0 = time.perf_counter()
        out = pipe(
            ex["text"],
            candidate_labels=hyps,
            hypothesis_template=CLASSIFICATION_HYPOTHESIS_TEMPLATE,
            multi_label=False,
        )
        upg_lat.append((time.perf_counter() - t0) * 1000.0)
        top_cat = CATEGORY_HYPOTHESES[out["labels"][0]]
        top_score = float(out["scores"][0])
        upg_preds.append(UNCERTAIN_CATEGORY if top_score < UNCERTAIN_SCORE_THRESHOLD else top_cat)

    m_upg = compute_classification_metrics(y_true, upg_preds, ALL_CATEGORIES)
    print(
        f"\n[Upgraded Descriptive Hypotheses + Other<{UNCERTAIN_SCORE_THRESHOLD:.2f}]\n"
        f"  Avg Inf: {sum(upg_lat)/len(upg_lat):.1f} ms | "
        f"Acc: {m_upg['accuracy']:.3f} ({m_upg['correct']}/{m_upg['total']}) | "
        f"Macro F1: {m_upg['macro_f1']:.3f}\n"
        f"  Per-class F1: "
        + ", ".join(f"{k}={v['f1']:.3f}" for k, v in m_upg["per_class"].items())
    )


if __name__ == "__main__":
    benchmark_sentiment_models()
    benchmark_ticket_classification()
