"""Model router mapping analysis tasks to registered Hugging Face models."""

from typing import Any, Dict, List, Optional

from config.settings import CATEGORIES
from core.model_manager import ModelManager, get_model_manager

TASK_TO_MODEL_KEY = {
    "classification": "classification",
    "sentiment": "sentiment",
}


class ModelRouter:
    """Routes analysis tasks to the appropriate model in ModelManager."""

    def __init__(self, manager: Optional[ModelManager] = None) -> None:
        self._manager = manager or get_model_manager()

    def get_model_for_task(self, task: str) -> str:
        """Return the registered model key for a given analysis task."""
        if task not in TASK_TO_MODEL_KEY:
            raise ValueError(f"Unsupported analysis task: {task}")
        return TASK_TO_MODEL_KEY[task]

    def classify_ticket(
        self, text: str, candidate_labels: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Run zero-shot classification and return category scores and timing."""
        labels = candidate_labels or CATEGORIES
        model_key = self.get_model_for_task("classification")
        res = self._manager.predict(model_key, text, candidate_labels=labels)
        raw = res["output"]
        scored = list(zip(raw["labels"], [float(s) for s in raw["scores"]]))
        return {
            "predicted_category": scored[0][0],
            "model_score": scored[0][1],
            "alternatives": [{"category": lbl, "model_score": sc} for lbl, sc in scored[1:]],
            "all_scores": scored,
            "model_id": res["model_id"],
            "load_time_ms": res["load_time_ms"],
            "inference_time_ms": res["inference_time_ms"],
        }

    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Run sentiment analysis and return predicted sentiment, both scores, and timing."""
        model_key = self.get_model_for_task("sentiment")
        res = self._manager.predict(model_key, text, top_k=None)
        raw_items = res["output"]
        if raw_items and isinstance(raw_items[0], list):
            raw_items = raw_items[0]

        scores = {str(item["label"]).upper(): float(item["score"]) for item in raw_items}
        predicted = max(scores, key=scores.get)
        return {
            "predicted_sentiment": predicted,
            "model_score": scores[predicted],
            "scores": scores,
            "model_id": res["model_id"],
            "load_time_ms": res["load_time_ms"],
            "inference_time_ms": res["inference_time_ms"],
        }
