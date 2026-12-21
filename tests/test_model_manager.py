"""Unit tests for ModelManager registry, lazy loading, caching, and error handling."""

import pytest

from core.model_manager import ModelInferenceError, ModelLoadError, ModelManager


def test_registry_initial_state():
    mgr = ModelManager(allow_cuda=False)
    models = mgr.list_models()
    assert len(models) == 6
    assert all(m["status"] == "Unloaded" for m in models)
    assert all(m["device"] == "unloaded" for m in models)


def test_unknown_model_key_raises():
    mgr = ModelManager(allow_cuda=False)
    with pytest.raises(KeyError):
        mgr.load_model("nonexistent")


def test_failed_download_raises_model_load_error(monkeypatch):
    def _fail(*args, **kwargs):
        raise OSError("Network unreachable")

    monkeypatch.setattr("core.model_manager._create_hf_pipeline", _fail)
    mgr = ModelManager(allow_cuda=False)
    with pytest.raises(ModelLoadError):
        mgr.load_model("classification")


def test_model_caching_avoids_reinitialization(monkeypatch):
    calls = {"init": 0}

    def _fake_init(task, model_id, device):
        calls["init"] += 1
        return lambda text: [{"label": "POSITIVE", "score": 0.99}]

    monkeypatch.setattr("core.model_manager._create_hf_pipeline", _fake_init)
    mgr = ModelManager(allow_cuda=False)

    first = mgr.predict("sentiment", "Great service!")
    second = mgr.predict("sentiment", "Still great!")

    assert calls["init"] == 1
    assert first["load_time_ms"] >= 0.0
    assert second["load_time_ms"] == 0.0


def test_cuda_oom_falls_back_to_cpu(monkeypatch):
    devices_tried = []

    def _fake_init(task, model_id, device):
        devices_tried.append(device)
        if device == 0:
            raise RuntimeError("CUDA out of memory")
        return lambda text: [{"label": "POSITIVE", "score": 0.95}]

    monkeypatch.setattr("core.model_manager._create_hf_pipeline", _fake_init)
    monkeypatch.setattr(ModelManager, "_resolve_device_index", lambda self, pref="auto": 0)

    mgr = ModelManager(allow_cuda=True)
    entry = mgr.load_model("sentiment")
    assert devices_tried == [0, -1]
    assert entry.device == "cpu"


def test_inference_error_raises_model_inference_error(monkeypatch):
    def _broken_pipe(*args, **kwargs):
        raise ValueError("Tokenizer failed")

    monkeypatch.setattr(
        "core.model_manager._create_hf_pipeline", lambda t, m, d: _broken_pipe
    )
    mgr = ModelManager(allow_cuda=False)
    with pytest.raises(ModelInferenceError):
        mgr.predict("sentiment", "Hello world")
