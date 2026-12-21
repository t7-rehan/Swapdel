"""Unit tests for multilingual language detection, routing, translation, and unsupported guards."""

import pytest

from core.language_detector import UnsupportedLanguageError, detect_language
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _MultilingualFakeManager:
    def predict(self, key: str, *args, **kwargs):
        if key == "classification":
            return {
                "output": {
                    "labels": [
                        "a billing, payment, or invoice matter",
                        "asking a general question about company policy, pricing, or service options",
                    ],
                    "scores": [0.90, 0.10],
                },
                "model_id": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                "device": "cpu",
                "load_time_ms": 10.0,
                "inference_time_ms": 5.0,
            }
        if key == "sentiment":
            return {
                "output": [{"label": "negative", "score": 0.85}],
                "model_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                "device": "cpu",
                "load_time_ms": 10.0,
                "inference_time_ms": 4.0,
            }
        if key == "multilingual_classifier":
            labels = kwargs.get("candidate_labels", [])
            if "positive appreciation or satisfaction" in labels:
                return {
                    "output": {
                        "labels": [
                            "negative complaint, frustration, or dissatisfaction",
                            "a neutral factual question or informational request",
                            "positive appreciation or satisfaction",
                        ],
                        "scores": [0.80, 0.15, 0.05],
                    },
                    "model_id": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
                    "device": "cpu",
                    "load_time_ms": 0.0,
                    "inference_time_ms": 12.0,
                }
            return {
                "output": {
                    "labels": [
                        "a billing, payment, or invoice matter",
                        "requesting a product return or monetary refund",
                    ],
                    "scores": [0.62, 0.38],
                },
                "model_id": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
                "device": "cpu",
                "load_time_ms": 20.0,
                "inference_time_ms": 15.0,
            }
        if key == "translator":
            return {
                "output": "Money was deducted twice for my order, please check.",
                "model_id": "Helsinki-NLP/opus-mt-mul-en",
                "device": "cpu",
                "load_time_ms": 15.0,
                "inference_time_ms": 10.0,
            }
        if key in ("embedding", "multilingual_embedding"):
            return {
                "output": [0.9, 0.1, 0.0],
                "model_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                "device": "cpu",
                "load_time_ms": 10.0,
                "inference_time_ms": 4.0,
            }
        raise KeyError(key)


def test_language_detection_en_hi_mr_and_unsupported():
    assert detect_language("My payment was deducted twice.").language_code == "en"
    assert detect_language("मेरे ऑर्डर के लिए पैसे दो बार काट लिए गए हैं।").language_code == "hi"
    assert detect_language("माझ्या ऑर्डरचे पैसे दोनदा कापले गेले आहेत, कृपया तपासा.").language_code == "mr"

    es = detect_language("Hola, mi pedido no ha llegado y quiero ayuda por favor.")
    assert es.is_supported is False

    ar = detect_language("مرحبا، لم يصل طلبي حتى الآن.")
    assert ar.is_supported is False
    assert "Arabic" in ar.language_name


def test_multilingual_model_selection():
    router = ModelRouter(manager=_MultilingualFakeManager())
    assert router.get_model_for_task("classification", "en") == "classification"
    assert router.get_model_for_task("classification", "hi") == "multilingual_classifier"
    assert router.get_model_for_task("classification", "mr") == "multilingual_classifier"
    assert router.get_model_for_task("sentiment", "en") == "sentiment"
    assert router.get_model_for_task("sentiment", "hi") == "multilingual_classifier"
    assert router.get_model_for_task("embedding", "mr") == "multilingual_embedding"


def test_hindi_marathi_ticket_preserves_original_with_optional_translation(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "ml_test.db")
    mgr = _MultilingualFakeManager()
    svc = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )

    hi_msg = "मेरे ऑर्डर के लिए पैसे दो बार काट लिए गए हैं, कृपया जांच करें।"
    res = svc.create_ticket(hi_msg, translate_to_english=True)
    tid = res["ticket_id"]
    a = res["analysis"]
    assert a.detected_language == "hi"
    assert a.language_name == "Hindi"
    assert a.message == hi_msg
    assert a.translated_message == "Money was deducted twice for my order, please check."
    assert a.classifier_model_id == "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

    saved = svc.get_ticket(tid)
    assert saved is not None
    assert saved["original_message"] == hi_msg
    assert saved["detected_language"] == "hi"
    assert saved["translated_message"] == a.translated_message


def test_unsupported_language_raises_clear_error(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "ml_unsupported.db")
    mgr = _MultilingualFakeManager()
    svc = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )
    with pytest.raises(UnsupportedLanguageError):
        svc.create_ticket("Bonjour, mon colis est en retard merci beaucoup.")
