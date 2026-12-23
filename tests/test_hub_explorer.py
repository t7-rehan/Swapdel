"""Unit and integration tests for Phase 21 Hugging Face Model Explorer."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from core.hub_explorer import (
    HubModelExplorer,
    filter_normalized_models,
    normalize_hub_model,
    run_controlled_explorer_inference,
)
from core.model_manager import ModelCompatibilityError, ModelManager
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


def _fake_model_info(
    repo_id: str,
    pipeline_tag: str = "text-classification",
    downloads: int | None = 50000,
    likes: int | None = 120,
    tags: list[str] | None = None,
    card_data: dict | None = None,
    library_name: str | None = "transformers",
    safetensors: dict | None = None,
    siblings: list[SimpleNamespace] | None = None,
    config: dict | None = None,
    last_modified: datetime | None = datetime(2026, 10, 15, tzinfo=timezone.utc),
    gated: bool = False,
):
    author = repo_id.split("/")[0] if "/" in repo_id else None
    return SimpleNamespace(
        id=repo_id,
        author=author,
        pipeline_tag=pipeline_tag,
        downloads=downloads,
        likes=likes,
        tags=tags if tags is not None else ["pytorch", "safetensors", "en", "license:apache-2.0"],
        card_data=card_data,
        library_name=library_name,
        safetensors=safetensors,
        siblings=siblings,
        used_storage=None,
        config=config or {"architectures": ["RobertaForSequenceClassification"]},
        last_modified=last_modified,
        gated=gated,
        private=False,
        disabled=False,
    )


def _sample_hub_catalog():
    return [
        _fake_model_info(
            "cardiffnlp/twitter-roberta-base-sentiment-latest",
            pipeline_tag="text-classification",
            downloads=1_200_000,
            likes=540,
            tags=["pytorch", "safetensors", "en", "license:cc-by-4.0"],
            siblings=[SimpleNamespace(rfilename="model.safetensors", size=475 * 1024 * 1024)],
            config={"architectures": ["RobertaForSequenceClassification"]},
        ),
        _fake_model_info(
            "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
            pipeline_tag="zero-shot-classification",
            downloads=220_000,
            likes=90,
            tags=["pytorch", "safetensors", "en", "hi", "mr", "multilingual", "license:mit"],
            safetensors={"total": 107_000_000},
            config={"architectures": ["XLMRobertaForSequenceClassification"]},
        ),
        _fake_model_info(
            "tiny-org/tiny-embed",
            pipeline_tag="sentence-similarity",
            downloads=45_000,
            likes=30,
            tags=["transformers", "onnx", "en", "license:apache-2.0"],
            siblings=[SimpleNamespace(rfilename="model.safetensors", size=85 * 1024 * 1024)],
            config={"architectures": ["BertModel"]},
        ),
        _fake_model_info(
            "danger-org/custom-remote-code-cls",
            pipeline_tag="text-classification",
            downloads=5_000,
            likes=5,
            tags=["pytorch", "custom_code"],
            siblings=[SimpleNamespace(rfilename="model.safetensors", size=120 * 1024 * 1024)],
            config={"architectures": ["CustomUnsafeArch"], "auto_map": {"AutoModel": "evil.py"}},
        ),
        _fake_model_info(
            "big-org/huge-llm-model",
            pipeline_tag="text-classification",
            downloads=900_000,
            likes=300,
            tags=["pytorch", "en", "license:apache-2.0"],
            siblings=[SimpleNamespace(rfilename="model.safetensors", size=2400 * 1024 * 1024)],
            config={"architectures": ["LlamaForCausalLM"]},
        ),
        SimpleNamespace(
            id="partial-org/missing-metadata-cls",
            author=None,
            pipeline_tag="text-classification",
            downloads=None,
            likes=None,
            tags=[],
            card_data=None,
            library_name=None,
            safetensors=None,
            siblings=None,
            used_storage=None,
            config=None,
            last_modified=None,
            gated=False,
            private=False,
            disabled=False,
        ),
    ]


def test_discovery_filters_missing_metadata_and_ttl_cache(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    catalog = _sample_hub_catalog()
    calls = {"list_models": 0, "model_info": 0}

    class _FakeHfApi:
        def list_models(self, **kwargs):
            calls["list_models"] += 1
            return list(catalog)

        def model_info(self, repo_id, **kwargs):
            calls["model_info"] += 1
            for item in catalog:
                if item.id == repo_id:
                    return item
            raise ValueError(f"Unknown {repo_id}")

    monkeypatch.setattr("core.hub_explorer._hub_client", lambda: _FakeHfApi())
    explorer = HubModelExplorer(cache_ttl_seconds=300)

    res1 = explorer.discover_models(
        task_filter="zero-shot-classification",
        language_filter="hi",
        license_filter="mit",
        min_downloads=100_000,
        framework_filter="safetensors",
    )
    assert res1["from_cache"] is False
    assert len(res1["models"]) == 1
    assert res1["models"][0]["model_id"] == "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    assert res1["models"][0]["size_mb"] == pytest.approx(408.2, abs=1.0)
    assert calls["list_models"] == 1

    # Second identical call hits TTL cache without re-querying Hub API
    res2 = explorer.discover_models(
        task_filter="zero-shot-classification",
        language_filter="hi",
        license_filter="mit",
        min_downloads=100_000,
        framework_filter="safetensors",
    )
    assert res2["from_cache"] is True
    assert calls["list_models"] == 1

    # Missing metadata entry normalizes safely without crashing filters
    all_models = [normalize_hub_model(m) for m in catalog]
    unknown_sz = filter_normalized_models(all_models, size_filter="Unknown size")
    assert len(unknown_sz) == 1
    assert unknown_sz[0]["model_id"] == "partial-org/missing-metadata-cls"
    assert unknown_sz[0]["license"] == "unknown"
    assert unknown_sz[0]["last_modified"] == "Unavailable"
    assert unknown_sz[0]["size_mb"] is None

    # Framework + size range filtering works cleanly
    tiny_onnx = filter_normalized_models(
        all_models,
        size_filter="Tiny (< 100 MB)",
        framework_filter="onnx",
    )
    assert [m["model_id"] for m in tiny_onnx] == ["tiny-org/tiny-embed"]


def test_offline_and_hub_errors_handled_gracefully(monkeypatch):
    explorer = HubModelExplorer()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    offline_res = explorer.discover_models(search="deberta")
    assert offline_res["models"] == []
    assert offline_res["offline_mode"] is True
    assert "offline" in offline_res["error"].lower()

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    explorer.clear_cache()

    class _ErrorHfApi:
        def list_models(self, **kwargs):
            raise ConnectionError("Hub API unreachable")

    monkeypatch.setattr("core.hub_explorer._hub_client", lambda: _ErrorHfApi())
    err_res = explorer.discover_models(search="deberta")
    assert err_res["models"] == []
    assert "unreachable" in err_res["error"].lower()


def test_security_guards_block_remote_code_large_models_unsupported_arch_and_unconfirmed(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    catalog = {m.id: m for m in _sample_hub_catalog()}
    downloads = {"count": 0}

    def _never_download_pipeline(*args, **kwargs):
        downloads["count"] += 1
        assert kwargs.get("trust_remote_code") is False
        return lambda text, **kw: [{"label": "POSITIVE", "score": 0.91}]

    class _FakeHfApi:
        def list_models(self, **kwargs):
            return list(catalog.values())

        def model_info(self, repo_id, **kwargs):
            return catalog[repo_id]

    monkeypatch.setattr("core.hub_explorer._hub_client", lambda: _FakeHfApi())
    monkeypatch.setattr("core.model_manager._create_hf_pipeline", _never_download_pipeline)

    store = SQLiteStore(db_path=tmp_path / "exp_sec.db")
    mgr = ModelManager(allow_cuda=False)
    monkeypatch.setattr(mgr, "is_model_cached_locally", lambda _mid: False)
    svc = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr, store=store)),
        store=store,
        manager=mgr,
    )

    # 1. Inspecting metadata & adding to experimental registry NEVER triggers downloads
    det = svc.get_hub_model_details("cardiffnlp/twitter-roberta-base-sentiment-latest")
    assert det["already_cached_locally"] is False
    assert det["size_mb"] == pytest.approx(475.0, abs=1.0)
    reg = svc.register_lab_model(
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "sentiment-analysis",
        validate_now=False,
    )
    assert reg["status"] == "Unloaded"
    assert downloads["count"] == 0

    # 2. Unconfirmed compatibility check or controlled inference is blocked before downloading
    with pytest.raises(ValueError, match="confirmation required"):
        svc.check_hub_model_compatibility(
            "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "sentiment-analysis",
            confirmed_download=False,
        )
    with pytest.raises(ValueError, match="confirmation is required"):
        svc.run_hub_controlled_inference_test(
            "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "sentiment-analysis",
            confirmed_download=False,
        )
    assert downloads["count"] == 0

    # 3. Remote code repository ('auto_map') and unsupported LlamaForCausalLM / oversized models are blocked
    with pytest.raises(ValueError, match="remote code"):
        svc.run_hub_controlled_inference_test(
            "danger-org/custom-remote-code-cls",
            "sentiment-analysis",
            confirmed_download=True,
        )
    with pytest.raises(ValueError, match="Unsupported architectures|safety cap"):
        svc.run_hub_controlled_inference_test(
            "big-org/huge-llm-model",
            "sentiment-analysis",
            confirmed_download=True,
        )
    with pytest.raises(ModelCompatibilityError, match="auto_map"):
        mgr.check_architecture_and_safety(
            "danger-org/custom-remote-code-cls",
            "sentiment-analysis",
            config_dict={"auto_map": {"AutoModel": "evil.py"}},
        )
    with pytest.raises(ModelCompatibilityError, match="Unsupported architecture"):
        mgr.check_architecture_and_safety(
            "big-org/huge-llm-model",
            "sentiment-analysis",
            config_dict={"architectures": ["LlamaForCausalLM"]},
        )
    assert downloads["count"] == 0

    # 4. Confirmed safe compatible model runs bounded test & enforces length limit
    with pytest.raises(ValueError, match="512 characters"):
        svc.run_hub_controlled_inference_test(
            "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "sentiment-analysis",
            sample_text="x" * 600,
            confirmed_download=True,
        )

    probe = svc.run_hub_controlled_inference_test(
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "sentiment-analysis",
        sample_text="Great support experience!",
        device_preference="cpu",
        confirmed_download=True,
    )
    assert downloads["count"] == 1
    assert probe["device"] == "cpu"
    assert "POSITIVE" in probe["summary"]
    assert probe["inference_time_ms"] >= 0.0


def test_explorer_ui_integration_with_registry_and_model_lab(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    catalog = {m.id: m for m in _sample_hub_catalog()}

    class _FakeHfApi:
        def list_models(self, **kwargs):
            return list(catalog.values())

        def model_info(self, repo_id, **kwargs):
            return catalog[repo_id]

    monkeypatch.setattr("core.hub_explorer._hub_client", lambda: _FakeHfApi())

    store = SQLiteStore(db_path=tmp_path / "exp_ui.db")
    mgr = ModelManager(allow_cuda=False)
    svc = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr, store=store)),
        store=store,
        manager=mgr,
    )

    import ui.components as components_ui
    import ui.model_lab as lab_ui
    import ui.model_registry_page as reg_ui

    for mod in (components_ui, reg_ui, lab_ui):
        monkeypatch.setattr(mod, "get_ticket_service", lambda: svc)

    at = AppTest.from_file(Path(__file__).resolve().parent.parent / "app.py", default_timeout=30)
    at.run()
    assert not at.exception, at.exception

    # Open Model Registry -> switch to Hugging Face Model Explorer subview
    at.button(key="nav_Model Registry").click().run()
    at.button(key="reg_subview_explorer").click().run()
    assert not at.exception, at.exception

    # Pick MiniLMv2 model card -> click Compare in Model Lab -> lands on Model Lab pre-selected
    at.button(key="exp_pick_MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli").click().run()
    assert not at.exception, at.exception
    at.button(key="exp_to_lab_MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli").click().run()
    assert not at.exception, at.exception

    assert at.session_state["active_page"] == "Model Lab"
    assert at.selectbox(key="lab_task_select").value == "zero-shot-classification"
    selected_lab = at.multiselect(key="lab_models_zero-shot-classification").value
    assert any("multilingual-MiniLMv2-L6-mnli-xnli" in k for k in selected_lab)
