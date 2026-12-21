"""Unit tests for ModelRouter with mocked ModelManager."""

import pytest

from config.settings import CATEGORY_HYPOTHESES, UNCERTAIN_CATEGORY
from core.model_router import ModelRouter, normalize_sentiment_label


class _FakeManager:
    def predict(self, key: str, *args, **kwargs):
        if key == "classification":
            return {
                "output": {
                    "labels": [
                        "a billing, payment, or invoice matter",
                        "asking a general question about company policy, pricing, or service options",
                    ],
                    "scores": [0.81, 0.19],
                },
                "model_id": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                "device": "cpu",
                "load_time_ms": 120.0,
                "inference_time_ms": 35.0,
            }
        if key == "sentiment":
            return {
                "output": [
                    {"label": "negative", "score": 0.72},
                    {"label": "neutral", "score": 0.22},
                    {"label": "positive", "score": 0.06},
                ],
                "model_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                "device": "cpu",
                "load_time_ms": 80.0,
                "inference_time_ms": 15.0,
            }
        if key == "embedding":
            text = str(args[0]).lower() if args else ""
            if "charged twice" in text or "two charges" in text or "deducted twice" in text:
                vec = [0.95, 0.20, 0.05]
            elif "invoice" in text or "confusing" in text:
                vec = [0.40, 0.85, 0.10]
            else:
                vec = [0.05, 0.10, 0.99]
            return {
                "output": vec,
                "model_id": "sentence-transformers/all-MiniLM-L6-v2",
                "device": "cpu",
                "load_time_ms": 40.0,
                "inference_time_ms": 8.0,
            }
        raise KeyError(key)


class _LowConfidenceManager:
    def predict(self, key: str, *args, **kwargs):
        if key == "classification":
            hyps = list(CATEGORY_HYPOTHESES.keys())
            return {
                "output": {"labels": hyps[:2], "scores": [0.24, 0.21]},
                "model_id": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 20.0,
            }
        raise KeyError(key)


def test_task_routing():
    router = ModelRouter(manager=_FakeManager())
    assert router.get_model_for_task("classification") == "classification"
    assert router.get_model_for_task("sentiment") == "sentiment"
    with pytest.raises(ValueError):
        router.get_model_for_task("unknown_task")


def test_classify_maps_descriptive_hypotheses_and_sentiment_normalizes():
    router = ModelRouter(manager=_FakeManager())
    clf = router.classify_ticket("Charged twice on my card.")
    assert clf["predicted_category"] == "Billing/Payment"
    assert clf["model_score"] == 0.81
    assert clf["alternatives"][0]["category"] == "General Inquiry"

    sent = router.analyze_sentiment("Charged twice on my card.")
    assert sent["predicted_sentiment"] == "NEGATIVE"
    assert sent["scores"]["NEUTRAL"] == 0.22
    assert sent["scores"]["POSITIVE"] == 0.06


def test_low_score_falls_back_to_other_uncertain():
    router = ModelRouter(manager=_LowConfidenceManager())
    clf = router.classify_ticket("Hello just checking in.")
    assert clf["predicted_category"] == UNCERTAIN_CATEGORY


def test_sentiment_label_normalization():
    assert normalize_sentiment_label("neutral") == "NEUTRAL"
    assert normalize_sentiment_label("LABEL_1") == "NEUTRAL"
    assert normalize_sentiment_label("POS") == "POSITIVE"
    assert normalize_sentiment_label("neg") == "NEGATIVE"
