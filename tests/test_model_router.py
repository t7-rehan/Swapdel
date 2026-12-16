"""Unit tests for ModelRouter with mocked ModelManager."""

import pytest

from core.model_router import ModelRouter


class _FakeManager:
    def predict(self, key: str, *args, **kwargs):
        if key == "classification":
            return {
                "output": {
                    "labels": ["Billing/Payment", "General Inquiry"],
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
                    {"label": "NEGATIVE", "score": 0.92},
                    {"label": "POSITIVE", "score": 0.08},
                ],
                "model_id": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                "device": "cpu",
                "load_time_ms": 80.0,
                "inference_time_ms": 15.0,
            }
        raise KeyError(key)


def test_task_routing():
    router = ModelRouter(manager=_FakeManager())
    assert router.get_model_for_task("classification") == "classification"
    assert router.get_model_for_task("sentiment") == "sentiment"
    with pytest.raises(ValueError):
        router.get_model_for_task("unknown_task")


def test_classify_and_sentiment_outputs():
    router = ModelRouter(manager=_FakeManager())
    clf = router.classify_ticket("Charged twice on my card.")
    assert clf["predicted_category"] == "Billing/Payment"
    assert clf["model_score"] == 0.81
    assert len(clf["alternatives"]) == 1

    sent = router.analyze_sentiment("Charged twice on my card.")
    assert sent["predicted_sentiment"] == "NEGATIVE"
    assert sent["scores"]["POSITIVE"] == 0.08
    assert sent["scores"]["NEGATIVE"] == 0.92
