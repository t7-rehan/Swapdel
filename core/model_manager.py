"""Centralized ModelManager with lazy loading, dynamic lab registration, and CPU/CUDA fallback."""

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.settings import ALLOW_CUDA, DEFAULT_DEVICE, MODEL_METADATA

SUPPORTED_TASKS = (
    "zero-shot-classification",
    "sentiment-analysis",
    "sentence-embedding",
    "translation",
)
_REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?$")


class _SentenceEmbeddingRunner:
    """Mean-pooled L2-normalized embedding runner built on Hugging Face transformers."""

    def __init__(self, model_id: str, device: int) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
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

    def __init__(self, model_id: str, device: int) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        self.model.eval()
        self._torch_device = "cuda:0" if device == 0 and torch.cuda.is_available() else "cpu"
        self.model.to(self._torch_device)

    def __call__(self, text: str, max_new_tokens: int = 128) -> str:
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        encoded = {k: v.to(self._torch_device) for k, v in encoded.items()}
        out_ids = self.model.generate(**encoded, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(out_ids[0], skip_special_tokens=True)


def _create_hf_pipeline(task: str, model_id: str, device: int) -> Any:
    """Lazily import transformers so app startup remains instant."""
    if task == "sentence-embedding":
        return _SentenceEmbeddingRunner(model_id=model_id, device=device)
    if task == "translation":
        return _TranslationRunner(model_id=model_id, device=device)

    from transformers import pipeline

    return pipeline(task, model=model_id, device=device)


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


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be downloaded or initialized."""


class ModelInferenceError(RuntimeError):
    """Raised when model inference fails at runtime."""


class ModelCompatibilityError(ValueError):
    """Raised when a Hugging Face model ID or task configuration is incompatible."""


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
    pipeline_obj: Optional[Any] = None
    device: str = "unloaded"
    load_time_ms: Optional[float] = None
    weights_memory_mb: Optional[float] = None
    rss_delta_mb: Optional[float] = None


class ModelManager:
    """Manages lazy loading, dynamic lab registration, caching, and device fallback."""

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
                is_experimental=False,
            )
            for key, meta in MODEL_METADATA.items()
        }

    @staticmethod
    def is_cuda_available() -> bool:
        """Check CUDA availability without importing torch at app startup."""
        import torch

        return bool(torch.cuda.is_available())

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

    def register_experimental_model(
        self,
        model_id: str,
        task: str,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> RegisteredModel:
        """Safely register an experimental model for Model Lab without altering production keys."""
        cleaned_id = self.validate_model_spec(model_id, task)
        for existing in self._registry.values():
            if existing.model_id == cleaned_id and existing.task == task:
                return existing

        key = f"lab::{task}::{cleaned_id}"
        entry = RegisteredModel(
            key=key,
            display_name=display_name or cleaned_id.split("/")[-1],
            model_id=cleaned_id,
            task=task,
            description=description or f"Experimental {task} model registered in Model Lab.",
            hf_url=f"https://huggingface.co/{cleaned_id}",
            is_experimental=True,
        )
        self._registry[key] = entry
        return entry

    def load_model(self, key: str, device_preference: str = "auto") -> RegisteredModel:
        """Lazily initialize and cache a model pipeline, falling back to CPU on GPU errors."""
        if key not in self._registry:
            raise KeyError(f"Model key '{key}' is not registered.")

        entry = self._registry[key]
        if entry.pipeline_obj is not None:
            want_cuda = device_preference.lower() == "cuda" and self.is_cuda_available()
            already_cuda = entry.device.startswith("cuda")
            if device_preference == "auto" or (want_cuda == already_cuda):
                return entry
            # Reload on explicitly requested device if different from cached device
            self.unload_model(key)

        device_idx = self._resolve_device_index(device_preference)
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
        entry.weights_memory_mb = _measure_model_weights_mb(entry.pipeline_obj)
        entry.rss_delta_mb = _measure_cuda_allocated_mb(entry.device)
        return entry

    def validate_model_compatibility(self, key: str, device_preference: str = "cpu") -> None:
        """Load and probe a registered model to verify output schema matches its task."""
        entry = self.load_model(key, device_preference=device_preference)
        try:
            if entry.task == "sentiment-analysis":
                out = entry.pipeline_obj("This order arrived on time.", top_k=None)
                items = out[0] if (out and isinstance(out[0], list)) else out
                if not items or not isinstance(items[0], dict) or "label" not in items[0]:
                    raise ModelCompatibilityError(
                        f"Model '{entry.model_id}' did not return sentiment label/score pairs."
                    )
            elif entry.task == "zero-shot-classification":
                out = entry.pipeline_obj(
                    "I need help with my invoice.",
                    candidate_labels=["Billing", "General"],
                )
                if not isinstance(out, dict) or "labels" not in out or "scores" not in out:
                    raise ModelCompatibilityError(
                        f"Model '{entry.model_id}' did not return zero-shot labels/scores."
                    )
            elif entry.task == "sentence-embedding":
                vec = entry.pipeline_obj("Checking embedding compatibility.")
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
        """Run inference on a registered model and return output with timing metadata."""
        if key not in self._registry:
            raise KeyError(f"Model key '{key}' is not registered.")

        was_loaded = self._registry[key].pipeline_obj is not None
        entry = self.load_model(key, device_preference=device_preference)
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

    def list_models(self, include_experimental: bool = True) -> List[Dict[str, Any]]:
        """Return metadata and current load status for registered models."""
        return [
            {
                "key": entry.key,
                "display_name": entry.display_name,
                "model_id": entry.model_id,
                "task": entry.task,
                "description": entry.description,
                "hf_url": entry.hf_url,
                "is_experimental": entry.is_experimental,
                "status": "Loaded" if entry.pipeline_obj is not None else "Unloaded",
                "device": entry.device,
                "load_time_ms": entry.load_time_ms,
                "weights_memory_mb": entry.weights_memory_mb,
                "rss_delta_mb": entry.rss_delta_mb,
            }
            for entry in self._registry.values()
            if include_experimental or not entry.is_experimental
        ]

    def unload_model(self, key: str) -> None:
        """Unload a single cached model pipeline."""
        if key not in self._registry:
            raise KeyError(f"Model key '{key}' is not registered.")
        entry = self._registry[key]
        entry.pipeline_obj = None
        entry.device = "unloaded"
        entry.load_time_ms = None
        entry.weights_memory_mb = None
        entry.rss_delta_mb = None

    def clear_cache(self) -> None:
        """Unload all cached pipelines."""
        for key in list(self._registry.keys()):
            self.unload_model(key)


_MODEL_MANAGER = ModelManager()


def get_model_manager() -> ModelManager:
    """Return the shared ModelManager singleton."""
    return _MODEL_MANAGER
