"""Model router mapping analysis tasks and detected languages to Hugging Face models."""

from typing import Any, Dict, List, Optional

from config.settings import (
    CATEGORY_HYPOTHESES,
    CLASSIFICATION_HYPOTHESIS_TEMPLATE,
    MULTILINGUAL_UNCERTAIN_SCORE_THRESHOLD,
    UNCERTAIN_CATEGORY,
    UNCERTAIN_SCORE_THRESHOLD,
)
from core.model_manager import ModelManager, get_model_manager

TASK_TO_MODEL_KEY = {
    "classification": "classification",
    "sentiment": "sentiment",
    "embedding": "embedding",
    "translation": "translator",
}

MULTILINGUAL_TASK_TO_MODEL_KEY = {
    "classification": "multilingual_classifier",
    "sentiment": "multilingual_classifier",
    "embedding": "multilingual_embedding",
    "translation": "translator",
}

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
    """Routes analysis tasks to language-appropriate models in ModelManager."""

    def __init__(self, manager: Optional[ModelManager] = None) -> None:
        self._manager = manager or get_model_manager()

    def get_model_for_task(self, task: str, language_code: str = "en") -> str:
        """Return the registered model key for a given analysis task and language."""
        if language_code in ("hi", "mr"):
            mapping = MULTILINGUAL_TASK_TO_MODEL_KEY
        else:
            mapping = TASK_TO_MODEL_KEY
        if task not in mapping:
            raise ValueError(f"Unsupported analysis task: {task}")
        return mapping[task]

    def classify_ticket(
        self,
        text: str,
        candidate_labels: Optional[List[str]] = None,
        uncertain_threshold: Optional[float] = None,
        language_code: str = "en",
        hypothesis_template: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run zero-shot classification using language-selected model, revision, and hypotheses."""
        model_key = self.get_model_for_task("classification", language_code=language_code)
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

        if candidate_labels is None:
            hypotheses = list(CATEGORY_HYPOTHESES.keys())
            res = self._manager.predict(
                model_key,
                text,
                candidate_labels=hypotheses,
                hypothesis_template=eff_template,
                multi_label=False,
            )
            raw = res["output"]
            scored = [
                (CATEGORY_HYPOTHESES.get(lbl, lbl), float(sc))
                for lbl, sc in zip(raw["labels"], raw["scores"])
            ]
        else:
            res = self._manager.predict(model_key, text, candidate_labels=candidate_labels)
            raw = res["output"]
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
            "model_id": res["model_id"],
            "model_revision": res.get("model_revision", ""),
            "uncertain_score_threshold": eff_threshold,
            "hypothesis_template": eff_template,
            "load_time_ms": res["load_time_ms"],
            "inference_time_ms": res["inference_time_ms"],
        }

    def analyze_sentiment(self, text: str, language_code: str = "en") -> Dict[str, Any]:
        """Run 3-class sentiment analysis appropriate for the detected language."""
        model_key = self.get_model_for_task("sentiment", language_code=language_code)

        if language_code in ("hi", "mr"):
            s_hyps = list(ZERO_SHOT_SENTIMENT_HYPOTHESES.keys())
            res = self._manager.predict(
                model_key,
                text,
                candidate_labels=s_hyps,
                hypothesis_template="The tone of this message is {}.",
                multi_label=False,
            )
            raw = res["output"]
            scores = {
                ZERO_SHOT_SENTIMENT_HYPOTHESES[lbl]: float(sc)
                for lbl, sc in zip(raw["labels"], raw["scores"])
            }
            predicted = max(scores, key=scores.get)
            return {
                "predicted_sentiment": predicted,
                "model_score": scores[predicted],
                "scores": scores,
                "model_id": res["model_id"],
                "model_revision": res.get("model_revision", ""),
                "load_time_ms": res["load_time_ms"],
                "inference_time_ms": res["inference_time_ms"],
            }

        res = self._manager.predict(model_key, text, top_k=None)
        raw_items = res["output"]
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
            "model_id": res["model_id"],
            "model_revision": res.get("model_revision", ""),
            "load_time_ms": res["load_time_ms"],
            "inference_time_ms": res["inference_time_ms"],
        }

    def translate_to_english(self, text: str) -> Dict[str, Any]:
        """Generate an optional English translation using OPUS-MT without replacing original text."""
        model_key = self.get_model_for_task("translation", language_code="hi")
        res = self._manager.predict(model_key, text)
        return {
            "translated_text": str(res["output"]).strip(),
            "model_id": res["model_id"],
            "model_revision": res.get("model_revision", ""),
            "load_time_ms": res["load_time_ms"],
            "inference_time_ms": res["inference_time_ms"],
        }
