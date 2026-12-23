"""Developer Model Playground engine for independent Hugging Face experimentation."""

import csv
from datetime import datetime, timezone
import io
import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    CATEGORIES,
    CLASSIFICATION_HYPOTHESIS_TEMPLATE,
)
from core.model_manager import ModelManager

PLAYGROUND_MAX_INPUT_CHARS = 4000
PLAYGROUND_MAX_LABELS = 20
PLAYGROUND_DEFAULT_LABELS = ", ".join(CATEGORIES)


def parse_candidate_labels(raw_labels: str) -> List[str]:
    """Parse comma- or newline-separated zero-shot candidate labels cleanly."""
    parts: List[str] = []
    seen: set[str] = set()
    for chunk in str(raw_labels or "").replace("\n", ",").split(","):
        cleaned = chunk.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            parts.append(cleaned)
    if len(parts) < 2:
        raise ValueError("Provide at least 2 distinct candidate labels for zero-shot classification.")
    if len(parts) > PLAYGROUND_MAX_LABELS:
        raise ValueError(f"Zero-shot classification supports at most {PLAYGROUND_MAX_LABELS} labels.")
    return parts


def validate_playground_params(task: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate task-specific inference parameters strictly against supported HF options."""
    raw = dict(params or {})
    if task == "zero-shot-classification":
        labels_val = raw.get("candidate_labels", PLAYGROUND_DEFAULT_LABELS)
        labels = (
            parse_candidate_labels(labels_val)
            if isinstance(labels_val, str)
            else parse_candidate_labels(", ".join(str(x) for x in labels_val))
        )
        template = str(raw.get("hypothesis_template") or CLASSIFICATION_HYPOTHESIS_TEMPLATE).strip()
        if "{}" not in template:
            raise ValueError("Hypothesis template must contain '{}' placeholder.")
        multi_label = bool(raw.get("multi_label", False))
        return {
            "candidate_labels": labels,
            "hypothesis_template": template,
            "multi_label": multi_label,
        }

    if task == "sentiment-analysis":
        return {"return_all_scores": bool(raw.get("return_all_scores", True))}

    if task == "sentence-embedding":
        dims = int(raw.get("preview_dims", 12))
        if dims < 4 or dims > 64:
            raise ValueError("Embedding preview dimensions must be between 4 and 64.")
        return {"preview_dims": dims}

    if task == "translation":
        max_toks = int(raw.get("max_new_tokens", 128))
        if max_toks < 16 or max_toks > 256:
            raise ValueError("max_new_tokens must be between 16 and 256.")
        return {"max_new_tokens": max_toks}

    raise ValueError(f"Unsupported task '{task}'.")


def _format_task_output(
    task: str, raw_output: Any, clean_params: Dict[str, Any]
) -> Dict[str, Any]:
    """Normalize actual Hugging Face outputs per task without inventing metrics."""
    if task == "zero-shot-classification":
        labels = [str(x) for x in (raw_output.get("labels") or [])]
        scores = [float(s) for s in (raw_output.get("scores") or [])]
        ranked = [
            {"label": lbl, "score": round(sc, 4)}
            for lbl, sc in zip(labels, scores)
        ]
        top_lbl = ranked[0]["label"] if ranked else "N/A"
        top_score = ranked[0]["score"] if ranked else None
        return {
            "predicted_label": top_lbl,
            "top_score": top_score,
            "ranked_scores": ranked,
            "raw_output": raw_output,
        }

    if task == "sentiment-analysis":
        items = raw_output
        if isinstance(items, list) and items and isinstance(items[0], list):
            items = items[0]
        if isinstance(items, dict):
            items = [items]
        ranked = sorted(
            [
                {"label": str(it["label"]), "score": round(float(it["score"]), 4)}
                for it in (items or [])
            ],
            key=lambda x: x["score"],
            reverse=True,
        )
        top_lbl = ranked[0]["label"] if ranked else "N/A"
        top_score = ranked[0]["score"] if ranked else None
        return {
            "predicted_label": top_lbl,
            "top_score": top_score,
            "ranked_scores": ranked,
            "raw_output": raw_output,
        }

    if task == "sentence-embedding":
        vec = [float(v) for v in raw_output]
        dims_n = int(clean_params.get("preview_dims", 12))
        return {
            "predicted_label": f"{len(vec)}-d vector",
            "top_score": None,
            "dimensions": len(vec),
            "vector_preview": [round(v, 5) for v in vec[:dims_n]],
            "raw_output": vec[:dims_n],
        }

    if task == "translation":
        text_out = str(raw_output).strip()
        return {
            "predicted_label": text_out,
            "top_score": None,
            "translated_text": text_out,
            "raw_output": text_out,
        }

    return {
        "predicted_label": str(raw_output),
        "top_score": None,
        "raw_output": raw_output,
    }


def run_playground_inference(
    manager: ModelManager,
    model_key: str,
    text: str,
    params: Optional[Dict[str, Any]] = None,
    device_preference: str = "cpu",
) -> Dict[str, Any]:
    """Execute one standalone inference run using the shared cached ModelManager."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter sample text before running inference.")
    cleaned_text = text.strip()
    if len(cleaned_text) > PLAYGROUND_MAX_INPUT_CHARS:
        raise ValueError(
            f"Playground input must not exceed {PLAYGROUND_MAX_INPUT_CHARS} characters."
        )

    models_by_key = {m["key"]: m for m in manager.list_models(include_experimental=True)}
    if model_key not in models_by_key:
        raise KeyError(f"Registered model key '{model_key}' not found.")

    meta = models_by_key[model_key]
    task = meta["task"]
    clean_params = validate_playground_params(task, params)
    was_cached_before = meta["status"] == "Loaded"

    predict_kwargs: Dict[str, Any] = {"device_preference": device_preference}
    if task == "zero-shot-classification":
        predict_kwargs.update(
            {
                "candidate_labels": clean_params["candidate_labels"],
                "hypothesis_template": clean_params["hypothesis_template"],
                "multi_label": clean_params["multi_label"],
            }
        )
    elif task == "sentiment-analysis":
        predict_kwargs["top_k"] = None if clean_params["return_all_scores"] else 1
    elif task == "translation":
        predict_kwargs["max_new_tokens"] = clean_params["max_new_tokens"]

    try:
        res = manager.predict(model_key, cleaned_text, **predict_kwargs)
        entry = manager._registry.get(model_key) if hasattr(manager, "_registry") else None
        refreshed = next(
            (m for m in manager.list_models(include_experimental=True) if m["key"] == model_key),
            meta,
        )
        cold_load_ms = (
            float(refreshed["load_time_ms"])
            if refreshed.get("load_time_ms") is not None
            else (
                float(entry.load_time_ms)
                if (entry is not None and entry.load_time_ms is not None)
                else None
            )
        )
        run_load_ms = round(float(res["load_time_ms"]), 2)
        formatted = _format_task_output(task, res["output"], clean_params)
        return {
            "status": "SUCCESS",
            "error_message": "",
            "model_key": model_key,
            "display_name": meta["display_name"],
            "model_id": res["model_id"],
            "model_revision": res.get("model_revision")
            or meta.get("resolved_revision")
            or meta.get("requested_revision")
            or "main",
            "is_experimental": bool(meta.get("is_experimental")),
            "task": task,
            "device": res["device"],
            "was_cached": was_cached_before,
            "load_time_ms": run_load_ms,
            "init_load_time_ms": round(cold_load_ms, 2) if cold_load_ms is not None else run_load_ms,
            "inference_time_ms": round(float(res["inference_time_ms"]), 2),
            "weights_memory_mb": (
                round(float(refreshed["weights_memory_mb"]), 1)
                if refreshed.get("weights_memory_mb") is not None
                else None
            ),
            "params_used": clean_params,
            **formatted,
        }
    except Exception as exc:
        return {
            "status": "FAILED",
            "error_message": str(exc),
            "model_key": model_key,
            "display_name": meta["display_name"],
            "model_id": meta["model_id"],
            "model_revision": meta.get("resolved_revision") or meta.get("requested_revision") or "main",
            "is_experimental": bool(meta.get("is_experimental")),
            "task": task,
            "device": meta.get("device", "unloaded"),
            "was_cached": was_cached_before,
            "load_time_ms": 0.0,
            "init_load_time_ms": meta.get("load_time_ms"),
            "inference_time_ms": 0.0,
            "weights_memory_mb": meta.get("weights_memory_mb"),
            "params_used": clean_params,
            "predicted_label": "FAILED",
            "top_score": None,
            "ranked_scores": [],
            "raw_output": None,
        }


def run_playground_comparison(
    manager: ModelManager,
    model_key_a: str,
    model_key_b: str,
    text: str,
    params: Optional[Dict[str, Any]] = None,
    device_preference: str = "cpu",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run identical input and parameters sequentially through two compatible models."""
    models_by_key = {m["key"]: m for m in manager.list_models(include_experimental=True)}
    if model_key_a not in models_by_key or model_key_b not in models_by_key:
        raise KeyError("Both selected comparison models must be registered.")
    task_a = models_by_key[model_key_a]["task"]
    task_b = models_by_key[model_key_b]["task"]
    if task_a != task_b:
        raise ValueError(
            f"Incompatible comparison tasks: '{task_a}' vs '{task_b}'. Choose two models sharing a task."
        )

    res_a = run_playground_inference(
        manager=manager,
        model_key=model_key_a,
        text=text,
        params=params,
        device_preference=device_preference,
    )
    res_b = run_playground_inference(
        manager=manager,
        model_key=model_key_b,
        text=text,
        params=params,
        device_preference=device_preference,
    )
    return res_a, res_b


def build_experiment_record(
    mode: str,
    task: str,
    text: str,
    params: Dict[str, Any],
    device_preference: str,
    runs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Create a serializable session history entry for replay and export."""
    return {
        "experiment_id": f"exp-{uuid.uuid4().hex[:8]}",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "mode": mode,
        "task": task,
        "text": text.strip(),
        "params": params,
        "device_preference": device_preference,
        "runs": runs,
    }


def experiments_to_csv_bytes(history: List[Dict[str, Any]]) -> bytes:
    """Flatten saved playground session experiments into downloadable UTF-8 CSV bytes."""
    columns = [
        "experiment_id",
        "timestamp_utc",
        "mode",
        "task",
        "model_key",
        "model_id",
        "model_revision",
        "status",
        "predicted_label",
        "top_score",
        "inference_time_ms",
        "load_time_ms",
        "init_load_time_ms",
        "was_cached",
        "device",
        "weights_memory_mb",
        "error_message",
        "input_text",
        "params_json",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    for exp in history:
        for run in exp.get("runs", []):
            writer.writerow(
                {
                    "experiment_id": exp.get("experiment_id", ""),
                    "timestamp_utc": exp.get("timestamp_utc", ""),
                    "mode": exp.get("mode", "single"),
                    "task": exp.get("task", run.get("task", "")),
                    "model_key": run.get("model_key", ""),
                    "model_id": run.get("model_id", ""),
                    "model_revision": run.get("model_revision", ""),
                    "status": run.get("status", ""),
                    "predicted_label": run.get("predicted_label", ""),
                    "top_score": run.get("top_score", ""),
                    "inference_time_ms": run.get("inference_time_ms", ""),
                    "load_time_ms": run.get("load_time_ms", ""),
                    "init_load_time_ms": run.get("init_load_time_ms", ""),
                    "was_cached": run.get("was_cached", ""),
                    "device": run.get("device", ""),
                    "weights_memory_mb": run.get("weights_memory_mb", ""),
                    "error_message": run.get("error_message", ""),
                    "input_text": exp.get("text", ""),
                    "params_json": json.dumps(exp.get("params", {}), sort_keys=True),
                }
            )
    return buf.getvalue().encode("utf-8")


def experiments_to_json_bytes(history: List[Dict[str, Any]]) -> bytes:
    """Serialize saved playground experiments cleanly as formatted UTF-8 JSON bytes."""
    return json.dumps(history, indent=2, default=str).encode("utf-8")
