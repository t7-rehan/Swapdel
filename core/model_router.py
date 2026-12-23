"""Model router dynamically selecting Hugging Face models by language, task, strategy, and health."""

import threading
import time
from typing import Any, Dict, List, Optional

from config.settings import (
    CATEGORY_HYPOTHESES,
    CLASSIFICATION_HYPOTHESIS_TEMPLATE,
    DEFAULT_ROUTING_STRATEGY,
    MULTILINGUAL_UNCERTAIN_SCORE_THRESHOLD,
    UNCERTAIN_CATEGORY,
    UNCERTAIN_SCORE_THRESHOLD,
)
from core.dynamic_routing import (
    evaluate_routing_candidates,
    execute_routed_prediction,
    validate_routing_strategy,
)
from core.model_manager import ModelManager, get_model_manager

ZERO_SHOT_SENTIMENT_HYPOTHESES = {
    "positive appreciation or satisfaction": "POSITIVE",
    "negative complaint, frustration, or dissatisfaction": "NEGATIVE",
    "a neutral factual question or informational request": "NEUTRAL",
}


def normalize_sentiment_label(raw_label: str) -> str:
    """Normalize Hugging Face sentiment labels into POSITIVE, NEGATIVE, or NEUTRAL."""
    upper = raw_label.strip().upper()
    if upper in ("POS", "POSITIVE", "LABEL_2"):
        return "POSITIVE"
    if upper in ("NEU", "NEUTRAL", "LABEL_1"):
        return "NEUTRAL"
    if upper in ("NEG", "NEGATIVE", "LABEL_0"):
        return "NEGATIVE"
    return upper


class ModelRouter:
    """Routes analysis tasks dynamically across candidate models using measured telemetry and fallbacks."""

    def __init__(
        self, manager: Optional[ModelManager] = None, store: Optional[Any] = None
    ) -> None:
        self._manager = manager or get_model_manager()
        self._store = store
        self._failure_lock = threading.RLock()
        self._session_failures: Dict[str, Dict[str, Any]] = {}

    def set_store(self, store: Any) -> None:
        """Attach a SQLiteStore for runtime latency, failure, and benchmark lookups."""
        self._store = store

    def record_model_failure(self, model_id: str, error: Exception) -> None:
        """Record an in-session failure so routing temporarily prioritizes healthy fallbacks."""
        with self._failure_lock:
            entry = self._session_failures.setdefault(
                model_id, {"count": 0, "last_failed_at": 0.0, "last_error": ""}
            )
            entry["count"] += 1
            entry["last_failed_at"] = time.time()
            entry["last_error"] = str(error)

    def clear_model_failure(self, model_id: str) -> None:
        """Clear transient cooldown after a model completes inference cleanly."""
        with self._failure_lock:
            self._session_failures.pop(model_id, None)

    def _runtime_and_benchmark_stats(
        self,
    ) -> tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        if self._store is None:
            return {}, {}
        rt = (
            self._store.get_model_runtime_stats()
            if hasattr(self._store, "get_model_runtime_stats")
            else {}
        )
        bm = (
            self._store.get_measured_benchmark_scores()
            if hasattr(self._store, "get_measured_benchmark_scores")
            else {}
        )
        return rt, bm

    def plan_routing(
        self,
        task: str,
        language_code: str = "en",
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
    ) -> Dict[str, Any]:
        """Compute ranked model candidates, selection reason, and hardware context without executing."""
        rt_stats, bm_stats = self._runtime_and_benchmark_stats()
        with self._failure_lock:
            sess_copy = {k: dict(v) for k, v in self._session_failures.items()}
        return evaluate_routing_candidates(
            task=task,
            language_code=language_code,
            strategy=routing_strategy,
            manager=self._manager,
            runtime_stats=rt_stats,
            benchmark_stats=bm_stats,
            session_failures=sess_copy,
        )

    def get_model_for_task(
        self,
        task: str,
        language_code: str = "en",
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
    ) -> str:
        """Return the top dynamically selected registered model key for a task and language."""
        plan = self.plan_routing(
            task=task, language_code=language_code, routing_strategy=routing_strategy
        )
        return str(plan["selected"]["model_key"])

    @staticmethod
    def _build_routing_decision(task: str, language_code: str, routed: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "task": task,
            "language_code": language_code,
            "routing_strategy": routed["routing_strategy"],
            "preferred_model_id": routed["preferred_model_id"],
            "selected_model_id": routed["model_id"],
            "selected_model_key": routed["model_key"],
            "alternative_models": [
                {
                    "model_key": c["model_key"],
                    "model_id": c["model_id"],
                    "display_name": c["display_name"],
                    "measured_accuracy": c["measured_accuracy"],
                    "measured_macro_f1": c["measured_macro_f1"],
                    "effective_latency_ms": c["effective_latency_ms"],
                    "estimated_memory_mb": c["estimated_memory_mb"],
                    "available": c["available"],
                    "cooldown_active": c["cooldown_active"],
                    "eval_source": c["eval_source"],
                }
                for c in routed["alternative_models"]
            ],
            "selection_reason": routed["selection_reason"],
            "fallback_triggered": bool(routed["fallback_triggered"]),
            "fallback_events": list(routed["fallback_events"]),
            "hardware": dict(routed["hardware"]),
            "inference_time_ms": round(float(routed["inference_time_ms"]), 2),
            "load_time_ms": round(float(routed["load_time_ms"]), 2),
        }

    def classify_ticket(
        self,
        text: str,
        candidate_labels: Optional[List[str]] = None,
        uncertain_threshold: Optional[float] = None,
        language_code: str = "en",
        hypothesis_template: Optional[str] = None,
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
    ) -> Dict[str, Any]:
        """Run dynamic zero-shot classification with strategy ranking and automatic fallback."""
        strategy = validate_routing_strategy(routing_strategy)
        plan = self.plan_routing(
            "classification", language_code=language_code, routing_strategy=strategy
        )
        eff_threshold = (
            uncertain_threshold
            if uncertain_threshold is not None
            else (
                MULTILINGUAL_UNCERTAIN_SCORE_THRESHOLD
                if language_code in ("hi", "mr")
                else UNCERTAIN_SCORE_THRESHOLD
            )
        )
        eff_template = hypothesis_template or CLASSIFICATION_HYPOTHESIS_TEMPLATE
        hyps = list(CATEGORY_HYPOTHESES.keys()) if candidate_labels is None else candidate_labels

        def _kwargs(_cand: Dict[str, Any]) -> Dict[str, Any]:
            if candidate_labels is None:
                return {
                    "candidate_labels": hyps,
                    "hypothesis_template": eff_template,
                    "multi_label": False,
                }
            return {"candidate_labels": hyps}

        routed = execute_routed_prediction(
            manager=self._manager,
            plan=plan,
            predict_args=(text,),
            predict_kwargs_fn=_kwargs,
            on_failure=lambda c, e: self.record_model_failure(c["model_id"], e),
        )
        self.clear_model_failure(routed["model_id"])

        raw = routed["output"]
        if candidate_labels is None:
            scored = [
                (CATEGORY_HYPOTHESES.get(lbl, lbl), float(sc))
                for lbl, sc in zip(raw["labels"], raw["scores"])
            ]
        else:
            scored = list(zip(raw["labels"], [float(s) for s in raw["scores"]]))

        top_category, top_score = scored[0]
        predicted_category = (
            UNCERTAIN_CATEGORY if top_score < eff_threshold else top_category
        )

        return {
            "predicted_category": predicted_category,
            "model_score": top_score,
            "alternatives": [{"category": lbl, "model_score": sc} for lbl, sc in scored[1:]],
            "all_scores": scored,
            "model_id": routed["model_id"],
            "model_revision": routed.get("model_revision", ""),
            "uncertain_score_threshold": eff_threshold,
            "hypothesis_template": eff_template,
            "load_time_ms": routed["load_time_ms"],
            "inference_time_ms": routed["inference_time_ms"],
            "routing_decision": self._build_routing_decision("classification", language_code, routed),
        }

    def analyze_sentiment(
        self,
        text: str,
        language_code: str = "en",
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
    ) -> Dict[str, Any]:
        """Run dynamic sentiment analysis with automatic fallback across NLI and classifier models."""
        strategy = validate_routing_strategy(routing_strategy)
        plan = self.plan_routing(
            "sentiment", language_code=language_code, routing_strategy=strategy
        )
        s_hyps = list(ZERO_SHOT_SENTIMENT_HYPOTHESES.keys())

        def _kwargs(cand: Dict[str, Any]) -> Dict[str, Any]:
            if cand["pipeline_task"] == "zero-shot-classification":
                return {
                    "candidate_labels": s_hyps,
                    "hypothesis_template": "The tone of this message is {}.",
                    "multi_label": False,
                }
            return {"top_k": None}

        routed = execute_routed_prediction(
            manager=self._manager,
            plan=plan,
            predict_args=(text,),
            predict_kwargs_fn=_kwargs,
            on_failure=lambda c, e: self.record_model_failure(c["model_id"], e),
        )
        self.clear_model_failure(routed["model_id"])

        raw = routed["output"]
        if isinstance(raw, dict) and "labels" in raw and "scores" in raw:
            scores = {
                ZERO_SHOT_SENTIMENT_HYPOTHESES[lbl]: float(sc)
                for lbl, sc in zip(raw["labels"], raw["scores"])
            }
        else:
            raw_items = raw
            if raw_items and isinstance(raw_items[0], list):
                raw_items = raw_items[0]
            scores = {
                normalize_sentiment_label(str(item["label"])): float(item["score"])
                for item in raw_items
            }
        predicted = max(scores, key=scores.get)

        return {
            "predicted_sentiment": predicted,
            "model_score": scores[predicted],
            "scores": scores,
            "model_id": routed["model_id"],
            "model_revision": routed.get("model_revision", ""),
            "load_time_ms": routed["load_time_ms"],
            "inference_time_ms": routed["inference_time_ms"],
            "routing_decision": self._build_routing_decision("sentiment", language_code, routed),
        }

    def translate_to_english(
        self,
        text: str,
        language_code: str = "hi",
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
    ) -> Dict[str, Any]:
        """Generate optional English translation via dynamically selected MarianMT model + fallback."""
        strategy = validate_routing_strategy(routing_strategy)
        plan = self.plan_routing(
            "translation", language_code=language_code, routing_strategy=strategy
        )
        routed = execute_routed_prediction(
            manager=self._manager,
            plan=plan,
            predict_args=(text,),
            predict_kwargs_fn=lambda _c: {},
            on_failure=lambda c, e: self.record_model_failure(c["model_id"], e),
        )
        self.clear_model_failure(routed["model_id"])
        return {
            "translated_text": str(routed["output"]).strip(),
            "model_id": routed["model_id"],
            "model_revision": routed.get("model_revision", ""),
            "load_time_ms": routed["load_time_ms"],
            "inference_time_ms": routed["inference_time_ms"],
            "routing_decision": self._build_routing_decision("translation", language_code, routed),
        }
