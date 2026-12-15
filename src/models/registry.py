"""Centralized model registry with lazy loading, caching, and CPU fallback."""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from transformers import pipeline

from src.config import CLASSIFIER_MODEL_ID, SENTIMENT_MODEL_ID


@dataclass
class ModelEntry:
    """Metadata and cached pipeline for a registered model."""

    key: str
    model_id: str
    task: str
    pipeline_obj: Optional[Any] = None
    device: str = "unloaded"


class ModelRegistry:
    """Manages lazy loading, caching, and device selection for Hugging Face models."""

    def __init__(self) -> None:
        self._models: Dict[str, ModelEntry] = {
            "classifier": ModelEntry(
                key="classifier",
                model_id=CLASSIFIER_MODEL_ID,
                task="zero-shot-classification",
            ),
            "sentiment": ModelEntry(
                key="sentiment",
                model_id=SENTIMENT_MODEL_ID,
                task="sentiment-analysis",
            ),
        }

    @staticmethod
    def _select_device() -> int:
        """Return 0 for CUDA GPU if available, otherwise -1 for CPU."""
        return 0 if torch.cuda.is_available() else -1

    def get_pipeline(self, key: str) -> Any:
        """Return a cached pipeline, loading it lazily on first access."""
        if key not in self._models:
            raise KeyError(f"Unknown model key: {key}")

        entry = self._models[key]
        if entry.pipeline_obj is not None:
            return entry.pipeline_obj

        device_idx = self._select_device()
        try:
            entry.pipeline_obj = pipeline(entry.task, model=entry.model_id, device=device_idx)
            entry.device = "cuda:0" if device_idx == 0 else "cpu"
        except RuntimeError:
            # Fallback to CPU if GPU memory allocation fails
            entry.pipeline_obj = pipeline(entry.task, model=entry.model_id, device=-1)
            entry.device = "cpu"
        return entry.pipeline_obj

    def list_models(self) -> list[Dict[str, str]]:
        """Return status metadata for all registered models."""
        return [
            {
                "key": e.key,
                "model_id": e.model_id,
                "task": e.task,
                "status": "Loaded" if e.pipeline_obj is not None else "Unloaded",
                "device": e.device,
            }
            for e in self._models.values()
        ]

    def clear_cache(self) -> None:
        """Unload all cached model pipelines."""
        for entry in self._models.values():
            entry.pipeline_obj = None
            entry.device = "unloaded"


_REGISTRY_SINGLETON = ModelRegistry()


def get_registry() -> ModelRegistry:
    """Return the shared ModelRegistry instance."""
    return _REGISTRY_SINGLETON
