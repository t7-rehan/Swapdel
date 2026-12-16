"""Centralized ModelManager with lazy loading, caching, and CPU/CUDA fallback."""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.settings import ALLOW_CUDA, DEFAULT_DEVICE, MODEL_METADATA


def _create_hf_pipeline(task: str, model_id: str, device: int) -> Any:
    """Lazily import transformers.pipeline so app startup remains instant."""
    from transformers import pipeline

    return pipeline(task, model=model_id, device=device)


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be downloaded or initialized."""


class ModelInferenceError(RuntimeError):
    """Raised when model inference fails at runtime."""


@dataclass
class RegisteredModel:
    """Registry entry for a managed Hugging Face model."""

    key: str
    display_name: str
    model_id: str
    task: str
    description: str
    hf_url: str
    pipeline_obj: Optional[Any] = None
    device: str = "unloaded"
    load_time_ms: Optional[float] = None


class ModelManager:
    """Manages lazy loading, caching, device selection, and inference timing."""

    def __init__(self, allow_cuda: bool = ALLOW_CUDA) -> None:
        self._allow_cuda = allow_cuda
        self._registry: Dict[str, RegisteredModel] = {
            key: RegisteredModel(
                key=key,
                display_name=meta["display_name"],
                model_id=meta["model_id"],
                task=meta["task"],
                description=meta["description"],
                hf_url=meta["hf_url"],
            )
            for key, meta in MODEL_METADATA.items()
        }

    def _resolve_device_index(self) -> int:
        """Return 0 for CUDA only when enabled and available; otherwise -1 for CPU."""
        if not self._allow_cuda:
            return -1
        import torch

        return 0 if torch.cuda.is_available() else -1

    def load_model(self, key: str) -> RegisteredModel:
        """Lazily initialize and cache a model pipeline, falling back to CPU on GPU errors."""
        if key not in self._registry:
            raise KeyError(f"Model key '{key}' is not registered.")

        entry = self._registry[key]
        if entry.pipeline_obj is not None:
            return entry

        device_idx = self._resolve_device_index()
        t0 = time.perf_counter()
        try:
            entry.pipeline_obj = _create_hf_pipeline(entry.task, entry.model_id, device_idx)
            entry.device = "cuda:0" if device_idx == 0 else DEFAULT_DEVICE
        except RuntimeError as gpu_err:
            if device_idx == 0:
                try:
                    entry.pipeline_obj = _create_hf_pipeline(entry.task, entry.model_id, -1)
                    entry.device = DEFAULT_DEVICE
                except Exception as cpu_err:
                    raise ModelLoadError(
                        f"Failed to load '{entry.model_id}' on GPU and CPU: {cpu_err}"
                    ) from cpu_err
            else:
                raise ModelLoadError(f"Failed to load '{entry.model_id}': {gpu_err}") from gpu_err
        except Exception as exc:
            raise ModelLoadError(f"Failed to download/load '{entry.model_id}': {exc}") from exc

        entry.load_time_ms = (time.perf_counter() - t0) * 1000.0
        return entry

    def predict(self, key: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Run inference on a registered model and return output with timing metadata."""
        if key not in self._registry:
            raise KeyError(f"Model key '{key}' is not registered.")

        was_loaded = self._registry[key].pipeline_obj is not None
        entry = self.load_model(key)
        t0 = time.perf_counter()
        try:
            output = entry.pipeline_obj(*args, **kwargs)
        except Exception as exc:
            raise ModelInferenceError(
                f"Inference failed for '{entry.model_id}': {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "output": output,
            "model_id": entry.model_id,
            "device": entry.device,
            "load_time_ms": 0.0 if was_loaded else (entry.load_time_ms or 0.0),
            "inference_time_ms": latency_ms,
        }

    def list_models(self) -> List[Dict[str, Any]]:
        """Return metadata and current load status for all registered models."""
        return [
            {
                "key": entry.key,
                "display_name": entry.display_name,
                "model_id": entry.model_id,
                "task": entry.task,
                "description": entry.description,
                "hf_url": entry.hf_url,
                "status": "Loaded" if entry.pipeline_obj is not None else "Unloaded",
                "device": entry.device,
                "load_time_ms": entry.load_time_ms,
            }
            for entry in self._registry.values()
        ]

    def unload_model(self, key: str) -> None:
        """Unload a single cached model pipeline."""
        if key not in self._registry:
            raise KeyError(f"Model key '{key}' is not registered.")
        entry = self._registry[key]
        entry.pipeline_obj = None
        entry.device = "unloaded"
        entry.load_time_ms = None

    def clear_cache(self) -> None:
        """Unload all cached pipelines."""
        for key in list(self._registry.keys()):
            self.unload_model(key)


_MODEL_MANAGER = ModelManager()


def get_model_manager() -> ModelManager:
    """Return the shared ModelManager singleton."""
    return _MODEL_MANAGER
