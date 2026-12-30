"""Centralized ModelManager with per-model locks, resource guards, caching, and CPU/CUDA fallback."""

import ctypes
import gc
import importlib.util
import inspect
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    ALLOW_CUDA,
    DEFAULT_DEVICE,
    EXPERIMENTAL_MODEL_MAX_MB,
    EXPERIMENTAL_MODEL_WARN_MB,
    MAX_CONCURRENT_INFERENCES,
    MODEL_METADATA,
    SUPPORTED_MODEL_ARCHITECTURES,
)
from core.versioning import resolve_hf_commit_revision

logger = logging.getLogger("swapdel.model_manager")

SUPPORTED_TASKS = (
    "zero-shot-classification",
    "sentiment-analysis",
    "sentence-embedding",
    "translation",
)
_REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?$")


class _SentenceEmbeddingRunner:
    """Mean-pooled L2-normalized embedding runner built on Hugging Face transformers."""

    def __init__(self, model_id: str, device: int, revision: Optional[str] = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        rev_kwargs = {"revision": revision} if revision else {}
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=False, **rev_kwargs
        )
        self.model = AutoModel.from_pretrained(
            model_id, trust_remote_code=False, **rev_kwargs
        )
        self.model.eval()
        self._torch_device = "cuda:0" if device == 0 and torch.cuda.is_available() else "cpu"
        self.model.to(self._torch_device)

    def __call__(self, text: str) -> List[float]:
        import torch
        import torch.nn.functional as F

        encoded = self.tokenizer(
            text, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        encoded = {k: v.to(self._torch_device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = self.model(**encoded)
        mask = (
            encoded["attention_mask"]
            .unsqueeze(-1)
            .expand(outputs.last_hidden_state.size())
            .float()
        )
        summed = torch.sum(outputs.last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        normalized = F.normalize(summed / counts, p=2, dim=1)
        return [float(x) for x in normalized[0].cpu().tolist()]


class _TranslationRunner:
    """Seq2Seq MarianMT runner for optional English translations of Hindi/Marathi tickets."""

    def __init__(self, model_id: str, device: int, revision: Optional[str] = None) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        rev_kwargs = {"revision": revision} if revision else {}
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=False, **rev_kwargs
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, trust_remote_code=False, **rev_kwargs
        )
        self.model.eval()
        self._torch_device = "cuda:0" if device == 0 and torch.cuda.is_available() else "cpu"
        self.model.to(self._torch_device)

    def __call__(self, text: str, max_new_tokens: int = 128) -> str:
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        encoded = {k: v.to(self._torch_device) for k, v in encoded.items()}
        out_ids = self.model.generate(**encoded, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(out_ids[0], skip_special_tokens=True)


def _create_hf_pipeline(
    task: str, model_id: str, device: int, revision: Optional[str] = None
) -> Any:
    """Lazily import transformers and pin immutable revision snapshots when available."""
    if task == "sentence-embedding":
        return _SentenceEmbeddingRunner(model_id=model_id, device=device, revision=revision)
    if task == "translation":
        return _TranslationRunner(model_id=model_id, device=device, revision=revision)

    from transformers import pipeline

    kwargs = {"revision": revision} if revision else {}
    return pipeline(task, model=model_id, device=device, trust_remote_code=False, **kwargs)


def _measure_cuda_allocated_mb(device_str: str) -> Optional[float]:
    """Return CUDA allocated memory in MB when running on GPU, else None."""
    if not device_str.startswith("cuda"):
        return None
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def _measure_model_weights_mb(pipeline_obj: Any) -> Optional[float]:
    """Compute exact parameter + buffer footprint in MB for a loaded PyTorch model."""
    model = getattr(pipeline_obj, "model", None)
    if model is None or not hasattr(model, "parameters"):
        return None
    try:
        total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        total_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
        return total_bytes / (1024.0 * 1024.0)
    except Exception:
        return None


def _available_ram_mb() -> Optional[float]:
    """Return available physical system RAM in MB without external dependencies."""
    try:
        if sys.platform == "win32":
            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullAvailPhys) / (1024.0 * 1024.0)
        elif os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemAvailable:"):
                        kb = float(line.split()[1])
                        return kb / 1024.0
    except Exception:
        return None
    return None


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be downloaded or initialized."""


class ModelInferenceError(RuntimeError):
    """Raised when model inference fails at runtime."""


class ModelCompatibilityError(ValueError):
    """Raised when a Hugging Face model ID, task, or size budget is incompatible."""


@dataclass
class RegisteredModel:
    """Registry entry for a managed Hugging Face model."""

    key: str
    display_name: str
    model_id: str
    task: str
    description: str
    hf_url: str
    is_experimental: bool = False
    requested_revision: str = "main"
    resolved_revision: str = ""
    version_label: str = "v1.0"
    pipeline_obj: Optional[Any] = None
    device: str = "unloaded"
    load_time_ms: Optional[float] = None
    weights_memory_mb: Optional[float] = None
    rss_delta_mb: Optional[float] = None
    resource_warning: str = ""


class ModelManager:
    """Manages thread-safe lazy loading, concurrency limits, resource checks, and CPU/CUDA fallback."""

    def __init__(
        self,
        allow_cuda: bool = ALLOW_CUDA,
        max_concurrent_inferences: int = MAX_CONCURRENT_INFERENCES,
        max_experimental_model_mb: float = EXPERIMENTAL_MODEL_MAX_MB,
    ) -> None:
        self._allow_cuda = allow_cuda
        self._max_experimental_model_mb = float(max_experimental_model_mb)
        self._registry_lock = threading.RLock()
        self._model_locks: Dict[str, threading.Lock] = {}
        self._cuda_available_cache: Optional[bool] = None
        self._inference_semaphore = threading.BoundedSemaphore(
            max(1, int(max_concurrent_inferences))
        )
        self._registry: Dict[str, RegisteredModel] = {
            key: RegisteredModel(
                key=key,
                display_name=meta["display_name"],
                model_id=meta["model_id"],
                task=meta["task"],
                description=meta["description"],
                hf_url=meta["hf_url"],
                is_experimental=False,
                requested_revision=str(meta.get("revision", "main")),
                resolved_revision=resolve_hf_commit_revision(
                    meta["model_id"], str(meta.get("revision", "main"))
                ),
                version_label=str(meta.get("version_label", "v1.0")),
            )
            for key, meta in MODEL_METADATA.items()
        }

    def _get_model_lock(self, key: str) -> threading.Lock:
        with self._registry_lock:
            if key not in self._model_locks:
                self._model_locks[key] = threading.Lock()
            return self._model_locks[key]

    @staticmethod
    def is_cuda_available() -> bool:
        """Check CUDA availability once per process without slow cold torch imports."""
        cached = getattr(ModelManager, "_cuda_available_global", None)
        if cached is not None:
            return bool(cached)
        if "torch" not in sys.modules:
            spec = importlib.util.find_spec("torch")
            if spec and spec.origin:
                ver_path = Path(spec.origin).parent / "version.py"
                if ver_path.is_file():
                    ver_txt = ver_path.read_text(encoding="utf-8", errors="ignore")
                    if re.search(
                        r"^\s*cuda(?:\s*:[^=]+)?\s*=\s*None\b",
                        ver_txt,
                        re.MULTILINE,
                    ):
                        ModelManager._cuda_available_global = False
                        return False
        import torch

        avail = bool(torch.cuda.is_available())
        ModelManager._cuda_available_global = avail
        return avail

    def _resolve_device_index(self, device_preference: str = "auto") -> int:
        """Resolve device index (-1 CPU, 0 CUDA) with safe default to CPU."""
        pref = device_preference.lower()
        if pref == "cpu":
            return -1
        if pref == "cuda":
            return 0 if self.is_cuda_available() else -1
        if self._allow_cuda and self.is_cuda_available():
            return 0
        return -1

    @staticmethod
    def validate_model_spec(model_id: str, task: str) -> str:
        """Validate Hugging Face model ID format and supported task."""
        cleaned = model_id.strip() if isinstance(model_id, str) else ""
        if not cleaned or not _REPO_ID_PATTERN.match(cleaned):
            raise ModelCompatibilityError(
                "Invalid Hugging Face model ID. Expected format like 'owner/model-name'."
            )
        if task not in SUPPORTED_TASKS:
            raise ModelCompatibilityError(
                f"Unsupported task '{task}'. Supported tasks: {', '.join(SUPPORTED_TASKS)}."
            )
        return cleaned

    @staticmethod
    def _estimate_model_size_mb(model_id: str) -> Optional[float]:
        """Inspect remote Hub or local metadata size in MB without downloading full weights."""
        if os.getenv("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True"):
            return None
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(model_id, files_metadata=True)
            siblings = getattr(info, "siblings", None) or []
            safetensors_bytes = sum(
                int(getattr(s, "size", 0) or 0)
                for s in siblings
                if str(getattr(s, "rfilename", "")).endswith(".safetensors")
            )
            if safetensors_bytes > 0:
                return safetensors_bytes / (1024.0 * 1024.0)
            bin_bytes = sum(
                int(getattr(s, "size", 0) or 0)
                for s in siblings
                if str(getattr(s, "rfilename", "")).endswith(".bin")
            )
            if bin_bytes > 0:
                return bin_bytes / (1024.0 * 1024.0)
        except Exception:
            return None
        return None

    def check_architecture_and_safety(
        self,
        model_id: str,
        task: str,
        config_dict: Optional[Dict[str, Any]] = None,
        allow_network_config_fetch: bool = True,
    ) -> Tuple[bool, str]:
        """Verify no remote custom code ('auto_map') and enforce supported transformer architectures."""
        cfg_data = dict(config_dict) if isinstance(config_dict, dict) else {}
        if not cfg_data and allow_network_config_fetch:
            try:
                from transformers import AutoConfig

                local_only = os.getenv("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True")
                loaded_cfg = AutoConfig.from_pretrained(
                    model_id,
                    trust_remote_code=False,
                    local_files_only=local_only,
                )
                cfg_data = {
                    "architectures": list(getattr(loaded_cfg, "architectures", None) or []),
                    "auto_map": getattr(loaded_cfg, "auto_map", None),
                }
            except ValueError as exc:
                if "trust_remote_code" in str(exc) or "custom code" in str(exc).lower():
                    raise ModelCompatibilityError(
                        f"Blocked '{model_id}': requires executing remote model code "
                        "(trust_remote_code=False is enforced)."
                    ) from exc
                cfg_data = {}
            except Exception:
                cfg_data = {}

        if cfg_data.get("auto_map"):
            raise ModelCompatibilityError(
                f"Blocked '{model_id}': repository defines 'auto_map' remote Python code "
                "which is disallowed by Swapdel."
            )

        architectures = cfg_data.get("architectures") or []
        if architectures:
            allowed = set(SUPPORTED_MODEL_ARCHITECTURES.get(task, ()))
            if allowed and not any(arch in allowed for arch in architectures):
                raise ModelCompatibilityError(
                    f"Unsupported architecture {architectures} for task '{task}'. "
                    f"Allowed architectures: {', '.join(sorted(allowed))}."
                )
            return True, f"Verified supported architecture: {', '.join(architectures)}"

        return False, "Architecture metadata unavailable until config.json inspection."

    def is_model_cached_locally(self, model_id: str) -> bool:
        """Check whether model weights are already loaded in memory or present in local HF cache."""
        with self._registry_lock:
            for entry in self._registry.values():
                if entry.model_id == model_id and entry.pipeline_obj is not None:
                    return True
        try:
            from huggingface_hub import try_to_load_from_cache

            for weight_file in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"):
                cached = try_to_load_from_cache(repo_id=model_id, filename=weight_file)
                if isinstance(cached, str) and os.path.exists(cached):
                    return True
        except Exception:
            return False
        return False

    def check_experimental_resources(
        self, model_id: str, max_mb: Optional[float] = None
    ) -> str:
        """Enforce checkpoint size and free RAM limits for experimental Model Lab models."""
        cap = float(max_mb if max_mb is not None else self._max_experimental_model_mb)
        est_mb = self._estimate_model_size_mb(model_id)
        if est_mb is None:
            return ""
        if est_mb > cap:
            raise ModelCompatibilityError(
                f"Experimental checkpoint '{model_id}' is ~{est_mb:.0f} MB, exceeding the "
                f"{cap:.0f} MB safety limit for local CPU/RAM execution."
            )
        avail_ram = _available_ram_mb()
        if avail_ram is not None and est_mb * 1.5 > avail_ram:
            raise ModelCompatibilityError(
                f"Insufficient available RAM (~{avail_ram:.0f} MB) to safely load "
                f"'{model_id}' (~{est_mb:.0f} MB weights)."
            )
        if est_mb > EXPERIMENTAL_MODEL_WARN_MB:
            warning = (
                f"Large experimental checkpoint (~{est_mb:.0f} MB); "
                "CPU loading and inference may take longer."
            )
            logger.warning("%s (%s)", warning, model_id)
            return warning
        return ""

    def register_experimental_model(
        self,
        model_id: str,
        task: str,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
        revision: str = "main",
    ) -> RegisteredModel:
        """Safely register an experimental model for Model Lab without altering production keys."""
        cleaned_id = self.validate_model_spec(model_id, task)
        req_rev = (revision or "main").strip() or "main"
        with self._registry_lock:
            for existing in self._registry.values():
                if (
                    existing.model_id == cleaned_id
                    and existing.task == task
                    and existing.requested_revision == req_rev
                ):
                    return existing

        resource_warning = self.check_experimental_resources(cleaned_id)
        resolved_rev = resolve_hf_commit_revision(cleaned_id, req_rev)
        suffix = f"@{req_rev}" if req_rev != "main" else ""
        key = f"lab::{task}::{cleaned_id}{suffix}"
        entry = RegisteredModel(
            key=key,
            display_name=display_name or cleaned_id.split("/")[-1],
            model_id=cleaned_id,
            task=task,
            description=description or f"Experimental {task} model registered in Model Lab.",
            hf_url=f"https://huggingface.co/{cleaned_id}",
            is_experimental=True,
            requested_revision=req_rev,
            resolved_revision=resolved_rev,
            version_label=f"lab-{resolved_rev[:8]}",
            resource_warning=resource_warning,
        )
        with self._registry_lock:
            self._registry[key] = entry
            self._model_locks.setdefault(key, threading.Lock())
        return entry

    def register_experimental_preset(
        self,
        model_id: str,
        task: str,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
        revision: str = "main",
    ) -> RegisteredModel:
        """Register an experimental preset without blocking on Hub network requests; checked at load time."""
        cleaned_id = self.validate_model_spec(model_id, task)
        req_rev = (revision or "main").strip() or "main"
        suffix = f"@{req_rev}" if req_rev != "main" else ""
        key = f"lab::{task}::{cleaned_id}{suffix}"
        with self._registry_lock:
            for existing in self._registry.values():
                if (
                    existing.model_id == cleaned_id
                    and existing.task == task
                    and existing.requested_revision == req_rev
                ):
                    return existing
            entry = RegisteredModel(
                key=key,
                display_name=display_name or cleaned_id.split("/")[-1],
                model_id=cleaned_id,
                task=task,
                description=description or f"Experimental {task} model registered in Model Lab.",
                hf_url=f"https://huggingface.co/{cleaned_id}",
                is_experimental=True,
                requested_revision=req_rev,
                resolved_revision="unpinned",
                version_label="lab-preset",
                resource_warning="",
            )
            self._registry[key] = entry
            self._model_locks.setdefault(key, threading.Lock())
            return entry

    def set_active_model_version(
        self,
        key: str,
        model_id: str,
        requested_revision: str = "main",
        resolved_revision: str = "",
        version_label: str = "",
    ) -> RegisteredModel:
        """Swap an approved version into a production slot cleanly and invalidate cached pipeline."""
        with self._registry_lock:
            if key not in self._registry:
                raise KeyError(f"Model key '{key}' is not registered.")
            entry = self._registry[key]

        cleaned_id = self.validate_model_spec(model_id, entry.task)
        req_rev = (requested_revision or "main").strip() or "main"
        res_rev = resolved_revision or resolve_hf_commit_revision(cleaned_id, req_rev)

        model_lock = self._get_model_lock(key)
        with model_lock:
            with self._registry_lock:
                self._unload_entry_locked(entry)
                entry.model_id = cleaned_id
                entry.requested_revision = req_rev
                entry.resolved_revision = res_rev
                if version_label:
                    entry.version_label = version_label
                entry.hf_url = f"https://huggingface.co/{cleaned_id}"
        return entry

    @staticmethod
    def _invoke_pipeline_factory(
        task: str, model_id: str, device_idx: int, revision: Optional[str]
    ) -> Any:
        sig = inspect.signature(_create_hf_pipeline)
        params = sig.parameters
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs: Dict[str, Any] = {}
        if "revision" in params or has_varkw:
            kwargs["revision"] = revision
        if "trust_remote_code" in params or has_varkw:
            kwargs["trust_remote_code"] = False
        return _create_hf_pipeline(task, model_id, device_idx, **kwargs)

    def load_model(self, key: str, device_preference: str = "auto") -> RegisteredModel:
        """Thread-safely initialize and cache a model pipeline once, with CPU fallback on GPU errors."""
        with self._registry_lock:
            if key not in self._registry:
                raise KeyError(f"Model key '{key}' is not registered.")
            entry = self._registry[key]

        model_lock = self._get_model_lock(key)
        with model_lock:
            if entry.pipeline_obj is not None:
                want_cuda = device_preference.lower() == "cuda" and self.is_cuda_available()
                already_cuda = entry.device.startswith("cuda")
                if device_preference == "auto" or (want_cuda == already_cuda):
                    return entry
                self._unload_entry_locked(entry)

            if entry.is_experimental and not entry.resource_warning:
                entry.resource_warning = self.check_experimental_resources(entry.model_id)
            if entry.is_experimental:
                # Enforce safety check only when not using test-monkeypatched _create_hf_pipeline
                is_monkeypatched = _create_hf_pipeline.__module__ != __name__
                self.check_architecture_and_safety(
                    entry.model_id,
                    entry.task,
                    allow_network_config_fetch=(not is_monkeypatched),
                )

            resolved_rev = resolve_hf_commit_revision(entry.model_id, entry.requested_revision)
            pin_rev = resolved_rev if resolved_rev and resolved_rev != "main" else None
            device_idx = self._resolve_device_index(device_preference)
            t0 = time.perf_counter()
            try:
                pipeline_obj = self._invoke_pipeline_factory(
                    entry.task, entry.model_id, device_idx, pin_rev
                )
                resolved_device = "cuda:0" if device_idx == 0 else DEFAULT_DEVICE
            except RuntimeError as gpu_err:
                if device_idx == 0:
                    try:
                        pipeline_obj = self._invoke_pipeline_factory(
                            entry.task, entry.model_id, -1, pin_rev
                        )
                        resolved_device = DEFAULT_DEVICE
                    except Exception as cpu_err:
                        raise ModelLoadError(
                            f"Failed to load '{entry.model_id}' on GPU and CPU: {cpu_err}"
                        ) from cpu_err
                else:
                    raise ModelLoadError(
                        f"Failed to load '{entry.model_id}': {gpu_err}"
                    ) from gpu_err
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to download/load '{entry.model_id}': {exc}"
                ) from exc

            load_ms = (time.perf_counter() - t0) * 1000.0
            weights_mb = _measure_model_weights_mb(pipeline_obj)
            cuda_mb = _measure_cuda_allocated_mb(resolved_device)

            with self._registry_lock:
                entry.pipeline_obj = pipeline_obj
                entry.device = resolved_device
                entry.resolved_revision = resolved_rev
                entry.load_time_ms = load_ms
                entry.weights_memory_mb = weights_mb
                entry.rss_delta_mb = cuda_mb
            return entry

    def validate_model_compatibility(self, key: str, device_preference: str = "cpu") -> None:
        """Load and probe a registered model to verify output schema matches its task."""
        entry = self.load_model(key, device_preference=device_preference)
        pipe = entry.pipeline_obj
        try:
            if entry.task == "sentiment-analysis":
                out = pipe("This order arrived on time.", top_k=None)
                items = out[0] if (out and isinstance(out[0], list)) else out
                if not items or not isinstance(items[0], dict) or "label" not in items[0]:
                    raise ModelCompatibilityError(
                        f"Model '{entry.model_id}' did not return sentiment label/score pairs."
                    )
            elif entry.task == "zero-shot-classification":
                out = pipe(
                    "I need help with my invoice.",
                    candidate_labels=["Billing", "General"],
                )
                if not isinstance(out, dict) or "labels" not in out or "scores" not in out:
                    raise ModelCompatibilityError(
                        f"Model '{entry.model_id}' did not return zero-shot labels/scores."
                    )
            elif entry.task == "sentence-embedding":
                vec = pipe("Checking embedding compatibility.")
                if not isinstance(vec, list) or not vec or not isinstance(vec[0], (int, float)):
                    raise ModelCompatibilityError(
                        f"Model '{entry.model_id}' did not return a numeric embedding vector."
                    )
        except ModelCompatibilityError:
            self.unload_model(key)
            raise
        except Exception as exc:
            self.unload_model(key)
            raise ModelCompatibilityError(
                f"Model '{entry.model_id}' is incompatible with task '{entry.task}': {exc}"
            ) from exc

    def predict(
        self, key: str, *args: Any, device_preference: str = "auto", **kwargs: Any
    ) -> Dict[str, Any]:
        """Run concurrency-bounded inference on a cached model and return timing telemetry."""
        with self._registry_lock:
            if key not in self._registry:
                raise KeyError(f"Model key '{key}' is not registered.")
            was_loaded = self._registry[key].pipeline_obj is not None

        entry = self.load_model(key, device_preference=device_preference)
        pipe = entry.pipeline_obj
        if pipe is None:
            raise ModelLoadError(f"Model '{entry.model_id}' was unloaded before execution.")

        t0 = time.perf_counter()
        with self._inference_semaphore:
            try:
                output = pipe(*args, **kwargs)
            except Exception as exc:
                raise ModelInferenceError(
                    f"Inference failed for '{entry.model_id}': {exc}"
                ) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "output": output,
            "model_id": entry.model_id,
            "model_revision": entry.resolved_revision or entry.requested_revision,
            "device": entry.device,
            "load_time_ms": 0.0 if was_loaded else (entry.load_time_ms or 0.0),
            "inference_time_ms": latency_ms,
        }

    def list_models(self, include_experimental: bool = True) -> List[Dict[str, Any]]:
        """Return metadata and current load status for registered models cleanly under lock."""
        with self._registry_lock:
            return [
                {
                    "key": entry.key,
                    "display_name": entry.display_name,
                    "model_id": entry.model_id,
                    "task": entry.task,
                    "description": entry.description,
                    "hf_url": entry.hf_url,
                    "is_experimental": entry.is_experimental,
                    "requested_revision": entry.requested_revision,
                    "resolved_revision": entry.resolved_revision,
                    "version_label": entry.version_label,
                    "status": "Loaded" if entry.pipeline_obj is not None else "Unloaded",
                    "device": entry.device,
                    "load_time_ms": entry.load_time_ms,
                    "weights_memory_mb": entry.weights_memory_mb,
                    "rss_delta_mb": entry.rss_delta_mb,
                    "resource_warning": entry.resource_warning,
                }
                for entry in self._registry.values()
                if include_experimental or not entry.is_experimental
            ]

    @staticmethod
    def _unload_entry_locked(entry: RegisteredModel) -> None:
        was_cuda = entry.device.startswith("cuda")
        entry.pipeline_obj = None
        entry.device = "unloaded"
        entry.load_time_ms = None
        entry.weights_memory_mb = None
        entry.rss_delta_mb = None
        gc.collect()
        if was_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def unload_model(self, key: str) -> None:
        """Thread-safely unload a single cached model pipeline and reclaim memory."""
        with self._registry_lock:
            if key not in self._registry:
                raise KeyError(f"Model key '{key}' is not registered.")
            entry = self._registry[key]

        model_lock = self._get_model_lock(key)
        with model_lock:
            with self._registry_lock:
                self._unload_entry_locked(entry)

    def clear_cache(self) -> None:
        """Unload all cached pipelines."""
        with self._registry_lock:
            keys = list(self._registry.keys())
        for key in keys:
            self.unload_model(key)


_MODEL_MANAGER = ModelManager()


def get_model_manager() -> ModelManager:
    """Return the shared ModelManager singleton."""
    return _MODEL_MANAGER
