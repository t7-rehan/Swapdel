"""Safe Hugging Face Hub model discovery, filtering, metadata caching, and controlled testing."""

from datetime import datetime
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    CATEGORY_HYPOTHESES,
    CLASSIFICATION_HYPOTHESIS_TEMPLATE,
    EXPERIMENTAL_MODEL_MAX_MB,
    HUB_EXPLORER_CACHE_TTL_SECONDS,
    HUB_EXPLORER_DEFAULT_LIMIT,
    HUB_EXPLORER_MAX_SAMPLE_CHARS,
    HUB_EXPLORER_TASK_MAP,
    SUPPORTED_MODEL_ARCHITECTURES,
)
from core.model_manager import ModelCompatibilityError, ModelManager

EXPLORER_TASK_FILTERS = (
    "All",
    "zero-shot-classification",
    "text-classification",
    "sentence-similarity",
    "feature-extraction",
    "translation",
)

EXPLORER_SIZE_FILTERS = (
    "Any",
    "Tiny (< 100 MB)",
    "Small (100 - 300 MB)",
    "Medium (300 - 600 MB)",
    "Large (> 600 MB)",
    "Within Safety Cap (<= 1500 MB)",
    "Unknown size",
)

EXPLORER_LANGUAGE_FILTERS = ("Any", "en", "hi", "mr", "multilingual")
EXPLORER_LICENSE_FILTERS = (
    "Any",
    "apache-2.0",
    "mit",
    "cc-by-4.0",
    "bsd-3-clause",
    "other",
    "unknown",
)
EXPLORER_FRAMEWORK_FILTERS = (
    "Any",
    "pytorch",
    "safetensors",
    "transformers",
    "onnx",
)

DEFAULT_CONTROLLED_PROMPTS = {
    "zero-shot-classification": "My payment was deducted twice for the same order.",
    "sentiment-analysis": "The package delivery was fast and support resolved my question politely.",
    "sentence-embedding": "Double payment charged on order #4021.",
    "translation": "मेरे ऑर्डर के लिए पैसे दो बार काट लिए गए हैं।",
}


def _hub_client():
    from huggingface_hub import HfApi

    return HfApi()


def _safe_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def _extract_card_field(card_data: Any, field: str) -> Any:
    if card_data is None:
        return None
    if isinstance(card_data, dict):
        return card_data.get(field)
    return getattr(card_data, field, None)


def _format_last_modified(val: Any) -> str:
    if val is None:
        return "Unavailable"
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d")
    text = str(val).strip()
    return text[:10] if len(text) >= 10 else (text or "Unavailable")


def _extract_license(card_data: Any, tags: List[str]) -> str:
    lic = _extract_card_field(card_data, "license")
    if isinstance(lic, list) and lic:
        lic = lic[0]
    if lic and str(lic).strip():
        return str(lic).strip().lower()
    for tag in tags:
        if tag.startswith("license:"):
            val = tag.split(":", 1)[1].strip().lower()
            if val:
                return val
    return "unknown"


def _extract_languages(card_data: Any, tags: List[str]) -> List[str]:
    langs = _safe_str_list(_extract_card_field(card_data, "language"))
    known_codes = {"en", "hi", "mr", "multilingual", "fr", "de", "es", "zh", "ar", "ja"}
    for tag in tags:
        low = tag.lower().strip()
        if low in known_codes or low.startswith("language:"):
            code = low.split(":", 1)[-1].strip()
            if code and code not in langs:
                langs.append(code)
    normalized: List[str] = []
    for item in langs:
        code = item.lower()
        if code not in normalized:
            normalized.append(code)
    return normalized


def _extract_frameworks(library_name: Optional[str], tags: List[str], safetensors: Any) -> List[str]:
    found: List[str] = []
    candidates = []
    if library_name:
        candidates.append(str(library_name).lower().strip())
    for tag in tags:
        low = str(tag).lower().strip()
        if low in ("pytorch", "tf", "tensorflow", "jax", "onnx", "safetensors", "transformers", "sentence-transformers"):
            candidates.append(low)
    if safetensors is not None:
        candidates.append("safetensors")
    for item in candidates:
        if item and item not in found:
            found.append(item)
    return found


def _estimate_size_from_info(info: Any) -> Tuple[Optional[float], str]:
    """Derive model weight size in MB strictly from Hub metadata (never fabricated)."""
    siblings = getattr(info, "siblings", None) or []
    sf_bytes = sum(
        int(getattr(s, "size", 0) or 0)
        for s in siblings
        if str(getattr(s, "rfilename", "")).endswith(".safetensors")
    )
    if sf_bytes > 0:
        return round(sf_bytes / (1024.0 * 1024.0), 1), "Exact safetensors file size"

    bin_bytes = sum(
        int(getattr(s, "size", 0) or 0)
        for s in siblings
        if str(getattr(s, "rfilename", "")).endswith(".bin")
    )
    if bin_bytes > 0:
        return round(bin_bytes / (1024.0 * 1024.0), 1), "Exact PyTorch bin size"

    used_storage = getattr(info, "used_storage", None)
    if isinstance(used_storage, (int, float)) and used_storage > 0:
        # used_storage covers entire repo; still grounded in Hub API bytes
        return round(float(used_storage) / (1024.0 * 1024.0), 1), "Repository storage metadata"

    safetensors = getattr(info, "safetensors", None)
    if isinstance(safetensors, dict):
        total_params = safetensors.get("total")
    else:
        total_params = getattr(safetensors, "total", None) if safetensors else None
    if isinstance(total_params, (int, float)) and total_params > 0:
        # Estimate FP32 footprint (~4 bytes/param) when byte sizes are omitted by list endpoint
        est_mb = (float(total_params) * 4.0) / (1024.0 * 1024.0)
        return round(est_mb, 1), f"Estimated FP32 from {int(total_params):,} params"

    return None, "Unavailable from Hub metadata"


def _evaluate_safety_and_resources(
    model_id: str,
    swapdel_task: Optional[str],
    size_mb: Optional[float],
    config_dict: Optional[Dict[str, Any]],
    tags: List[str],
    gated: Any,
    private: Any,
    disabled: Any,
) -> Dict[str, Any]:
    """Assess remote code policy, supported architecture allowlist, and resource budget."""
    cfg = config_dict if isinstance(config_dict, dict) else {}
    architectures = [str(a) for a in (cfg.get("architectures") or []) if a]
    has_remote_code = bool(cfg.get("auto_map")) or any(
        t.lower() in ("custom_code", "trust_remote_code") for t in tags
    )

    est_ram_mb = round(size_mb * 1.5, 1) if size_mb is not None else None
    exceeds_cap = bool(size_mb is not None and size_mb > EXPERIMENTAL_MODEL_MAX_MB)

    arch_supported: Optional[bool] = None
    arch_note = "Architecture metadata unavailable until config check"
    if swapdel_task and architectures:
        allowed = set(SUPPORTED_MODEL_ARCHITECTURES.get(swapdel_task, ()))
        arch_supported = any(a in allowed for a in architectures)
        arch_note = (
            f"Supported: {', '.join(architectures)}"
            if arch_supported
            else f"Unsupported architectures: {', '.join(architectures)}"
        )
    elif swapdel_task is None:
        arch_supported = False
        arch_note = "Task is outside Swapdel supported NLP pipelines"

    safety_block_reason = ""
    if disabled:
        safety_block_reason = "Repository is marked disabled on Hugging Face Hub."
    elif private:
        safety_block_reason = "Private repository cannot be queried as a public model."
    elif gated:
        safety_block_reason = "Gated repository requires Hub token approval before access."
    elif has_remote_code:
        safety_block_reason = "Blocked: repository specifies custom remote code ('auto_map'); trust_remote_code=False is enforced."
    elif arch_supported is False:
        safety_block_reason = f"Blocked: {arch_note}."
    elif exceeds_cap:
        safety_block_reason = (
            f"Blocked from auto-load: ~{size_mb:.0f} MB exceeds {EXPERIMENTAL_MODEL_MAX_MB:.0f} MB safety cap."
        )

    if safety_block_reason:
        status = "Blocked"
    elif arch_supported is True:
        status = "Safe (Verified Arch)"
    else:
        status = "Verify Config Before Load"

    if size_mb is None:
        resource_tier = "Unknown (metadata missing)"
    elif size_mb <= 100.0:
        resource_tier = "Tiny · Fast CPU"
    elif size_mb <= 300.0:
        resource_tier = "Small · CPU friendly"
    elif size_mb <= 600.0:
        resource_tier = "Medium · CPU moderate latency"
    elif size_mb <= EXPERIMENTAL_MODEL_MAX_MB:
        resource_tier = "Large · High RAM / slower CPU"
    else:
        resource_tier = "Oversized (> safety cap)"

    return {
        "architectures": architectures,
        "has_remote_code": has_remote_code,
        "architecture_supported": arch_supported,
        "architecture_note": arch_note,
        "estimated_ram_mb": est_ram_mb,
        "exceeds_size_cap": exceeds_cap,
        "resource_tier": resource_tier,
        "safety_status": status,
        "safety_block_reason": safety_block_reason,
    }


def normalize_hub_model(info: Any) -> Dict[str, Any]:
    """Normalize raw huggingface_hub ModelInfo into a safe, missing-field-tolerant dict."""
    repo_id = str(getattr(info, "id", "") or "").strip()
    author = getattr(info, "author", None) or (
        repo_id.split("/", 1)[0] if "/" in repo_id else "huggingface"
    )
    model_name = repo_id.split("/", 1)[-1] if "/" in repo_id else repo_id
    tags = [str(t) for t in (getattr(info, "tags", None) or []) if t]
    card_data = getattr(info, "card_data", None)
    hub_task = str(getattr(info, "pipeline_tag", None) or "unspecified")
    swapdel_task = HUB_EXPLORER_TASK_MAP.get(hub_task)

    downloads_raw = getattr(info, "downloads", None)
    downloads = int(downloads_raw) if isinstance(downloads_raw, (int, float)) else None
    likes_raw = getattr(info, "likes", None)
    likes = int(likes_raw) if isinstance(likes_raw, (int, float)) else None

    lic = _extract_license(card_data, tags)
    languages = _extract_languages(card_data, tags)
    frameworks = _extract_frameworks(
        getattr(info, "library_name", None), tags, getattr(info, "safetensors", None)
    )
    size_mb, size_source = _estimate_size_from_info(info)
    config_raw = getattr(info, "config", None)
    config_dict = config_raw if isinstance(config_raw, dict) else {}

    safety = _evaluate_safety_and_resources(
        model_id=repo_id,
        swapdel_task=swapdel_task,
        size_mb=size_mb,
        config_dict=config_dict,
        tags=tags,
        gated=getattr(info, "gated", False),
        private=getattr(info, "private", False),
        disabled=getattr(info, "disabled", False),
    )

    return {
        "model_id": repo_id,
        "model_name": model_name,
        "author": str(author),
        "downloads": downloads,
        "likes": likes,
        "hub_task": hub_task,
        "swapdel_task": swapdel_task,
        "license": lic,
        "languages": languages,
        "frameworks": frameworks,
        "size_mb": size_mb,
        "size_source": size_source,
        "last_modified": _format_last_modified(getattr(info, "last_modified", None)),
        "hf_url": f"https://huggingface.co/{repo_id}",
        "gated": bool(getattr(info, "gated", False)),
        "tags": tags[:20],
        **safety,
    }


def filter_normalized_models(
    models: List[Dict[str, Any]],
    task_filter: str = "All",
    size_filter: str = "Any",
    language_filter: str = "Any",
    license_filter: str = "Any",
    min_downloads: int = 0,
    framework_filter: str = "Any",
) -> List[Dict[str, Any]]:
    """Apply client-side filtering safely on normalized Hub records with graceful missing fields."""
    out: List[Dict[str, Any]] = []
    for m in models:
        if task_filter != "All":
            mapped_target = HUB_EXPLORER_TASK_MAP.get(task_filter, task_filter)
            if m["hub_task"] != task_filter and m["swapdel_task"] != mapped_target:
                continue

        dl = m["downloads"] if m["downloads"] is not None else 0
        if min_downloads > 0 and dl < min_downloads:
            continue

        if language_filter != "Any":
            langs = m["languages"]
            if language_filter == "multilingual":
                if "multilingual" not in langs and len(langs) < 3:
                    continue
            elif language_filter not in langs:
                continue

        if license_filter != "Any":
            lic = m["license"]
            if license_filter == "unknown":
                if lic != "unknown":
                    continue
            elif license_filter == "other":
                if lic in ("unknown", "apache-2.0", "mit", "cc-by-4.0", "bsd-3-clause"):
                    continue
            elif license_filter not in lic:
                continue

        if framework_filter != "Any":
            fws = [f.lower() for f in m["frameworks"]]
            if framework_filter.lower() not in fws:
                continue

        sz = m["size_mb"]
        if size_filter == "Tiny (< 100 MB)":
            if sz is None or sz >= 100.0:
                continue
        elif size_filter == "Small (100 - 300 MB)":
            if sz is None or not (100.0 <= sz <= 300.0):
                continue
        elif size_filter == "Medium (300 - 600 MB)":
            if sz is None or not (300.0 < sz <= 600.0):
                continue
        elif size_filter == "Large (> 600 MB)":
            if sz is None or sz <= 600.0:
                continue
        elif size_filter == "Within Safety Cap (<= 1500 MB)":
            if sz is not None and sz > EXPERIMENTAL_MODEL_MAX_MB:
                continue
        elif size_filter == "Unknown size":
            if sz is not None:
                continue

        out.append(m)
    return out


class HubModelExplorer:
    """Thread-safe Hugging Face Hub discovery client with TTL caching and resource safety checks."""

    def __init__(self, cache_ttl_seconds: int = HUB_EXPLORER_CACHE_TTL_SECONDS) -> None:
        self._ttl = max(1, int(cache_ttl_seconds))
        self._lock = threading.RLock()
        self._query_cache: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}
        self._detail_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def clear_cache(self) -> None:
        """Clear cached Hub metadata queries and details."""
        with self._lock:
            self._query_cache.clear()
            self._detail_cache.clear()

    def discover_models(
        self,
        search: str = "",
        task_filter: str = "All",
        size_filter: str = "Any",
        language_filter: str = "Any",
        license_filter: str = "Any",
        min_downloads: int = 0,
        framework_filter: str = "Any",
        sort: str = "downloads",
        limit: int = HUB_EXPLORER_DEFAULT_LIMIT,
    ) -> Dict[str, Any]:
        """Discover public models via official Hugging Face Hub API with filters and TTL cache."""
        clean_search = search.strip()
        cache_key = (
            clean_search.lower(),
            task_filter,
            size_filter,
            language_filter,
            license_filter,
            int(min_downloads),
            framework_filter,
            sort,
            int(limit),
        )
        now = time.time()
        with self._lock:
            cached = self._query_cache.get(cache_key)
            if cached and (now - cached[0]) <= self._ttl:
                return {**cached[1], "from_cache": True}

        if os.getenv("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True"):
            return {
                "models": [],
                "total_fetched": 0,
                "from_cache": False,
                "offline_mode": True,
                "error": "Hugging Face Hub discovery is unavailable while HF_HUB_OFFLINE=1.",
            }

        try:
            api = _hub_client()
            expand_fields = [
                "author",
                "downloads",
                "likes",
                "tags",
                "cardData",
                "config",
                "lastModified",
                "library_name",
                "pipeline_tag",
                "safetensors",
                "siblings",
                "gated",
                "private",
                "disabled",
            ]
            hub_filters: List[str] = []
            if framework_filter != "Any":
                hub_filters.append(framework_filter)
            if language_filter != "Any" and language_filter != "multilingual":
                hub_filters.append(language_filter)
            if license_filter not in ("Any", "other", "unknown"):
                hub_filters.append(f"license:{license_filter}")

            raw_items: List[Any] = []
            fetch_limit = max(25, min(60, int(limit) * 3))
            if task_filter != "All":
                raw_items = list(
                    api.list_models(
                        search=clean_search or None,
                        pipeline_tag=task_filter,
                        filter=hub_filters or None,
                        sort=sort,
                        limit=fetch_limit,
                        expand=expand_fields,
                    )
                )
            elif clean_search:
                raw_items = list(
                    api.list_models(
                        search=clean_search,
                        filter=hub_filters or None,
                        sort=sort,
                        limit=fetch_limit,
                        expand=expand_fields,
                    )
                )
            else:
                # Focus default discovery across Swapdel's supported NLP task tags cleanly
                per_tag = max(5, fetch_limit // 4)
                seen_ids: set[str] = set()
                for tag in (
                    "zero-shot-classification",
                    "text-classification",
                    "sentence-similarity",
                    "translation",
                ):
                    for item in api.list_models(
                        pipeline_tag=tag,
                        filter=hub_filters or None,
                        sort=sort,
                        limit=per_tag,
                        expand=expand_fields,
                    ):
                        rid = str(getattr(item, "id", "") or "")
                        if rid and rid not in seen_ids:
                            seen_ids.add(rid)
                            raw_items.append(item)

            normalized = [normalize_hub_model(item) for item in raw_items if getattr(item, "id", None)]
            for item_dict in normalized:
                with self._lock:
                    self._detail_cache.setdefault(item_dict["model_id"], (now, item_dict))

            filtered = filter_normalized_models(
                normalized,
                task_filter=task_filter,
                size_filter=size_filter,
                language_filter=language_filter,
                license_filter=license_filter,
                min_downloads=int(min_downloads),
                framework_filter=framework_filter,
            )
            payload = {
                "models": filtered[: int(limit)],
                "total_fetched": len(normalized),
                "from_cache": False,
                "offline_mode": False,
                "error": "",
            }
            with self._lock:
                self._query_cache[cache_key] = (now, payload)
            return payload
        except Exception as exc:
            return {
                "models": [],
                "total_fetched": 0,
                "from_cache": False,
                "offline_mode": False,
                "error": f"Hub discovery failed: {exc}",
            }

    def get_model_details(
        self, model_id: str, manager: Optional[ModelManager] = None
    ) -> Dict[str, Any]:
        """Inspect full Hub metadata (including exact file sizes & config) without downloading weights."""
        clean_id = ModelManager.validate_model_spec(model_id, "sentiment-analysis")
        now = time.time()
        detail: Optional[Dict[str, Any]] = None
        with self._lock:
            cached = self._detail_cache.get(clean_id)
            if cached and (now - cached[0]) <= self._ttl and cached[1].get("_full_detail"):
                detail = dict(cached[1])

        if detail is None:
            if os.getenv("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True"):
                raise RuntimeError(
                    "Hugging Face Hub metadata lookup is disabled while HF_HUB_OFFLINE=1."
                )
            api = _hub_client()
            info = api.model_info(clean_id, files_metadata=True)
            detail = normalize_hub_model(info)
            detail["_full_detail"] = True
            with self._lock:
                self._detail_cache[clean_id] = (now, dict(detail))

        if manager is not None:
            detail["already_cached_locally"] = manager.is_model_cached_locally(clean_id)
        else:
            detail["already_cached_locally"] = False
        return detail


def run_controlled_explorer_inference(
    manager: ModelManager,
    model_id: str,
    swapdel_task: str,
    sample_text: str,
    device_preference: str = "cpu",
    confirmed_download: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one bounded, architecture-verified inference probe with remote code disabled."""
    ModelManager.validate_model_spec(model_id, swapdel_task)
    cleaned_text = (sample_text or "").strip() or DEFAULT_CONTROLLED_PROMPTS.get(
        swapdel_task, "My payment was charged twice."
    )
    if len(cleaned_text) > HUB_EXPLORER_MAX_SAMPLE_CHARS:
        raise ValueError(
            f"Controlled test input cannot exceed {HUB_EXPLORER_MAX_SAMPLE_CHARS} characters."
        )

    meta = metadata or {}
    if meta.get("safety_block_reason"):
        raise ModelCompatibilityError(str(meta["safety_block_reason"]))

    config_dict = {"architectures": meta.get("architectures", [])}
    if meta.get("has_remote_code"):
        config_dict["auto_map"] = {"blocked": True}

    already_cached = manager.is_model_cached_locally(model_id)
    if not already_cached and not confirmed_download:
        size_hint = (
            f" (~{meta['size_mb']:.1f} MB weights)" if meta.get("size_mb") is not None else ""
        )
        raise ValueError(
            f"Explicit download confirmation is required before downloading '{model_id}'{size_hint}."
        )

    manager.check_experimental_resources(model_id)
    manager.check_architecture_and_safety(model_id, swapdel_task, config_dict=config_dict or None)
    entry = manager.register_experimental_model(model_id=model_id, task=swapdel_task)
    manager.validate_model_compatibility(entry.key, device_preference=device_preference)

    if swapdel_task == "zero-shot-classification":
        res = manager.predict(
            entry.key,
            cleaned_text,
            candidate_labels=list(CATEGORY_HYPOTHESES.keys()),
            hypothesis_template=CLASSIFICATION_HYPOTHESIS_TEMPLATE,
            multi_label=False,
            device_preference=device_preference,
        )
        raw = res["output"]
        top_lbl = CATEGORY_HYPOTHESES.get(raw["labels"][0], raw["labels"][0])
        summary = f"Top category: {top_lbl} (score {float(raw['scores'][0]):.3f})"
        preview = [
            {
                "category": CATEGORY_HYPOTHESES.get(lbl, lbl),
                "score": round(float(sc), 4),
            }
            for lbl, sc in zip(raw["labels"][:3], raw["scores"][:3])
        ]
    elif swapdel_task == "sentiment-analysis":
        res = manager.predict(
            entry.key, cleaned_text, top_k=None, device_preference=device_preference
        )
        raw = res["output"]
        items = raw[0] if (raw and isinstance(raw[0], list)) else raw
        top = max(items, key=lambda x: float(x["score"]))
        summary = f"Top label: {top['label']} (score {float(top['score']):.3f})"
        preview = [
            {"label": str(it["label"]), "score": round(float(it["score"]), 4)}
            for it in items
        ]
    elif swapdel_task == "sentence-embedding":
        res = manager.predict(entry.key, cleaned_text, device_preference=device_preference)
        vec = res["output"]
        summary = f"Generated {len(vec)}-dimensional embedding vector"
        preview = {"dimensions": len(vec), "first_5_values": [round(float(v), 4) for v in vec[:5]]}
    elif swapdel_task == "translation":
        res = manager.predict(entry.key, cleaned_text, device_preference=device_preference)
        translated = str(res["output"]).strip()
        summary = f"Translation: {translated}"
        preview = {"translated_text": translated}
    else:
        raise ModelCompatibilityError(f"Unsupported controlled test task '{swapdel_task}'.")

    loaded_entry = manager._registry.get(entry.key)
    return {
        "model_id": model_id,
        "model_key": entry.key,
        "task": swapdel_task,
        "sample_text": cleaned_text,
        "device": res["device"],
        "load_time_ms": round(float(res["load_time_ms"]), 2),
        "inference_time_ms": round(float(res["inference_time_ms"]), 2),
        "weights_memory_mb": (
            round(float(loaded_entry.weights_memory_mb), 1)
            if (loaded_entry and loaded_entry.weights_memory_mb is not None)
            else None
        ),
        "summary": summary,
        "preview": preview,
    }
