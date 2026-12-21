"""Unit tests for Model Lab dynamic registration, validation, and benchmarking."""

import pytest

from core.model_lab import compare_models, ensure_lab_presets, predictions_dataframe, summary_dataframe
from core.model_manager import ModelCompatibilityError, ModelManager
from evaluation.lab_dataset import LAB_EVAL_DATASET


def test_dynamic_registration_and_validation():
    mgr = ModelManager(allow_cuda=False)
    with pytest.raises(ModelCompatibilityError):
        mgr.register_experimental_model("bad model id with spaces", "sentiment-analysis")
    with pytest.raises(ModelCompatibilityError):
        mgr.register_experimental_model("org/valid-model", "text-generation")

    entry = mgr.register_experimental_model(
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "sentiment-analysis",
        display_name="SST-2 Baseline",
    )
    assert entry.is_experimental is True
    assert entry.key.startswith("lab::sentiment-analysis::")

    # Production registry remains untouched when include_experimental=False
    prod_only = mgr.list_models(include_experimental=False)
    assert len(prod_only) == 6
    assert all(not m["is_experimental"] for m in prod_only)


def test_compatibility_probe_rejects_invalid_output(monkeypatch):
    def _bad_pipe(task, model_id, device):
        return lambda *args, **kwargs: {"unexpected": "schema"}

    monkeypatch.setattr("core.model_manager._create_hf_pipeline", _bad_pipe)
    mgr = ModelManager(allow_cuda=False)
    entry = mgr.register_experimental_model("org/broken-sentiment", "sentiment-analysis")
    with pytest.raises(ModelCompatibilityError):
        mgr.validate_model_compatibility(entry.key, device_preference="cpu")


def test_compare_models_end_to_end_mocked(monkeypatch):
    def _mock_pipe(task, model_id, device):
        if "cardiffnlp" in model_id:
            def _fn(text, **kwargs):
                lower = text.lower()
                if "thank" in lower or "appreciate" in lower or "great" in lower or "effortless" in lower:
                    return [{"label": "positive", "score": 0.91}]
                if "policy" in lower or "where" in lower or "can you" in lower:
                    return [{"label": "neutral", "score": 0.85}]
                return [{"label": "negative", "score": 0.88}]

            return _fn
        return lambda text, **kwargs: [{"label": "NEGATIVE", "score": 0.95}]

    monkeypatch.setattr("core.model_manager._create_hf_pipeline", _mock_pipe)
    mgr = ModelManager(allow_cuda=False)
    ensure_lab_presets(mgr)

    keys = [
        "sentiment",
        "lab::sentiment-analysis::distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    ]
    subset = LAB_EVAL_DATASET[:6]
    results = compare_models(mgr, keys, subset, task="sentiment-analysis", device_preference="cpu")
    assert len(results) == 2

    df = summary_dataframe(results)
    assert list(df["Model ID"]) == [
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    ]
    assert (df["Accuracy"] >= 0.0).all()
    assert (df["Macro F1"] >= 0.0).all()

    pred_df = predictions_dataframe(results)
    assert len(pred_df) == 12
    assert "Cold Load (ms)" in df.columns
    assert "Warm Avg Inf (ms)" in df.columns

