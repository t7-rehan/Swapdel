"""Dynamic model routing engine driven by language, task, measured performance, hardware, and failures."""

from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.settings import (
    CLASSIFIER_MODEL_ID,
    DEFAULT_ROUTING_STRATEGY,
    EMBEDDING_MODEL_ID,
    MULTILINGUAL_CLASSIFIER_MODEL_ID,
    MULTILINGUAL_EMBEDDING_MODEL_ID,
    ROUTING_FAILURE_COOLDOWN_SECONDS,
    ROUTING_STRATEGIES,
    SENTIMENT_MODEL_ID,
    TRANSLATION_MODEL_ID,
)
from core.model_manager import (
    ModelCompatibilityError,
    ModelInferenceError,
    ModelLoadError,
    _available_ram_mb,
)

# Measured metrics strictly from Swapdel evaluation runs (no fabricated benchmarks).
MEASURED_BASELINE_EVALUATIONS: Dict[str, Dict[str, Any]] = {
    CLASSIFIER_MODEL_ID: {
        "metrics_by_task_lang": {
            ("classification", "en"): {"accuracy": 0.929, "macro_f1": 0.927},
        },
        "warm_latency_ms": None,  # Measured live in SQLite inference_events
        "approx_weights_mb": 270.0,
        "eval_source": "Dev Eval Set (n=28, EN): Acc 0.929, Macro F1 0.927",
    },
    SENTIMENT_MODEL_ID: {
        "metrics_by_task_lang": {
            ("sentiment", "en"): {"accuracy": 0.9524, "macro_f1": 0.9522},
        },
        "warm_latency_ms": 71.3,
        "approx_weights_mb": 475.5,
        "eval_source": "Lab Held-Out Set (n=21, EN): Acc 0.9524, Macro F1 0.9522, Warm 71.3 ms",
    },
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english": {
        "metrics_by_task_lang": {
            ("sentiment", "en"): {"accuracy": 0.5238, "macro_f1": 0.4848},
        },
        "warm_latency_ms": 29.9,
        "approx_weights_mb": 255.4,
        "eval_source": "Lab Held-Out Set (n=21, EN binary): Acc 0.5238, Macro F1 0.4848, Warm 29.9 ms",
    },
    MULTILINGUAL_CLASSIFIER_MODEL_ID: {
        "metrics_by_task_lang": {
            ("classification", "hi"): {"accuracy": 0.857},
            ("classification", "mr"): {"accuracy": 0.571},
            ("sentiment", "hi"): {"accuracy": 1.000, "macro_f1": 1.000},
            ("sentiment", "mr"): {"accuracy": 0.857, "macro_f1": 0.852},
        },
        "warm_latency_ms": 10315.0,
        "approx_weights_mb": 1065.0,
        "eval_source": "Multilingual Eval (HI/MR, n=7 each): HI Cat 0.857 / Sent F1 1.000; MR Cat 0.571 / Sent F1 0.852",
    },
    "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli": {
        "metrics_by_task_lang": {},
        "warm_latency_ms": None,
        "approx_weights_mb": 410.0,
        "eval_source": "Not yet benchmarked on Swapdel eval sets (6-layer lightweight multilingual NLI)",
    },
    "lxyuan/distilbert-base-multilingual-cased-sentiments-student": {
        "metrics_by_task_lang": {},
        "warm_latency_ms": None,
        "approx_weights_mb": 515.0,
        "eval_source": "Not yet benchmarked on Swapdel eval sets (3-class DistilBERT multilingual sentiment)",
    },
    EMBEDDING_MODEL_ID: {
        "metrics_by_task_lang": {},
        "warm_latency_ms": None,
        "approx_weights_mb": 86.6,
        "eval_source": "Measured weights: 86.6 MB (384-d English embeddings)",
    },
    MULTILINGUAL_EMBEDDING_MODEL_ID: {
        "metrics_by_task_lang": {},
        "warm_latency_ms": None,
        "approx_weights_mb": 450.0,
        "eval_source": "Multilingual 384-d embeddings (~118M params)",
    },
    TRANSLATION_MODEL_ID: {
        "metrics_by_task_lang": {},
        "warm_latency_ms": None,
        "approx_weights_mb": 300.0,
        "eval_source": "OPUS-MT mul->en (~300 MB MarianMT)",
    },
    "Helsinki-NLP/opus-mt-hi-en": {
        "metrics_by_task_lang": {},
        "warm_latency_ms": None,
        "approx_weights_mb": 290.0,
        "eval_source": "Not yet benchmarked (OPUS-MT hi->en dedicated MarianMT)",
    },
    "Helsinki-NLP/opus-mt-mr-en": {
        "metrics_by_task_lang": {},
        "warm_latency_ms": None,
        "approx_weights_mb": 290.0,
        "eval_source": "Not yet benchmarked (OPUS-MT mr->en dedicated MarianMT)",
    },
}


@dataclass(frozen=True)
class RoutingCandidateSpec:
    """Candidate model option eligible for a (task, language) routing plan."""

    model_key: str
    model_id: str
    display_name: str
    pipeline_task: str  # "zero-shot-classification", "sentiment-analysis", "sentence-embedding", "translation"
    supported_languages: Tuple[str, ...]
    base_role_rank: int  # 0 = primary default for language, higher = fallback / alternative
    speed_tier: int  # Lower = faster architecture tier (used strictly as tie-breaker when unmeasured)
    quality_tier: int  # Lower = stronger language-native quality tier when unmeasured
    notes: str = ""


TASK_CANDIDATES: Dict[str, List[RoutingCandidateSpec]] = {
    "classification": [
        RoutingCandidateSpec(
            model_key="classification",
            model_id=CLASSIFIER_MODEL_ID,
            display_name="DeBERTa Zero-Shot Classification (EN)",
            pipeline_task="zero-shot-classification",
            supported_languages=("en",),
            base_role_rank=0,
            speed_tier=0,
            quality_tier=0,
            notes="Primary EN zero-shot classifier",
        ),
        RoutingCandidateSpec(
            model_key="multilingual_classifier",
            model_id=MULTILINGUAL_CLASSIFIER_MODEL_ID,
            display_name="mDeBERTa-v3 Multilingual NLI",
            pipeline_task="zero-shot-classification",
            supported_languages=("hi", "mr", "en"),
            base_role_rank=0,
            speed_tier=3,
            quality_tier=0,
            notes="Primary HI/MR zero-shot NLI; cross-lingual fallback for EN",
        ),
        RoutingCandidateSpec(
            model_key="lab::zero-shot-classification::MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
            model_id="MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
            display_name="Multilingual MiniLMv2-L6 NLI",
            pipeline_task="zero-shot-classification",
            supported_languages=("hi", "mr", "en"),
            base_role_rank=1,
            speed_tier=1,
            quality_tier=2,
            notes="6-layer lightweight multilingual NLI for faster/smaller fallback",
        ),
    ],
    "sentiment": [
        RoutingCandidateSpec(
            model_key="sentiment",
            model_id=SENTIMENT_MODEL_ID,
            display_name="CardiffNLP RoBERTa 3-Class Sentiment (EN)",
            pipeline_task="sentiment-analysis",
            supported_languages=("en",),
            base_role_rank=0,
            speed_tier=2,
            quality_tier=0,
            notes="Primary EN 3-class sentiment",
        ),
        RoutingCandidateSpec(
            model_key="lab::sentiment-analysis::distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            model_id="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            display_name="DistilBERT SST-2 (Fast Binary Fallback)",
            pipeline_task="sentiment-analysis",
            supported_languages=("en",),
            base_role_rank=1,
            speed_tier=0,
            quality_tier=3,
            notes="Fast/light EN binary sentiment (lacks NEUTRAL class)",
        ),
        RoutingCandidateSpec(
            model_key="multilingual_classifier",
            model_id=MULTILINGUAL_CLASSIFIER_MODEL_ID,
            display_name="mDeBERTa-v3 Multilingual NLI Sentiment",
            pipeline_task="zero-shot-classification",
            supported_languages=("hi", "mr", "en"),
            base_role_rank=0,
            speed_tier=3,
            quality_tier=0,
            notes="Primary HI/MR 3-class NLI sentiment; fallback for EN",
        ),
        RoutingCandidateSpec(
            model_key="lab::sentiment-analysis::lxyuan/distilbert-base-multilingual-cased-sentiments-student",
            model_id="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
            display_name="DistilBERT Multilingual 3-Class Sentiment",
            pipeline_task="sentiment-analysis",
            supported_languages=("hi", "mr", "en"),
            base_role_rank=1,
            speed_tier=1,
            quality_tier=1,
            notes="Fast single-pass 3-class multilingual sentiment alternative",
        ),
    ],
    "embedding": [
        RoutingCandidateSpec(
            model_key="embedding",
            model_id=EMBEDDING_MODEL_ID,
            display_name="MiniLM-L6-v2 Embeddings (EN)",
            pipeline_task="sentence-embedding",
            supported_languages=("en",),
            base_role_rank=0,
            speed_tier=0,
            quality_tier=0,
            notes="Primary EN 384-d sentence embeddings",
        ),
        RoutingCandidateSpec(
            model_key="multilingual_embedding",
            model_id=MULTILINGUAL_EMBEDDING_MODEL_ID,
            display_name="Multilingual MiniLM-L12 Embeddings",
            pipeline_task="sentence-embedding",
            supported_languages=("hi", "mr", "en"),
            base_role_rank=0,
            speed_tier=1,
            quality_tier=0,
            notes="Primary HI/MR multilingual 384-d embeddings; fallback for EN",
        ),
    ],
    "translation": [
        RoutingCandidateSpec(
            model_key="translator",
            model_id=TRANSLATION_MODEL_ID,
            display_name="OPUS-MT Multilingual -> EN",
            pipeline_task="translation",
            supported_languages=("hi", "mr"),
            base_role_rank=0,
            speed_tier=1,
            quality_tier=0,
            notes="Primary multilingual MarianMT translator",
        ),
        RoutingCandidateSpec(
            model_key="lab::translation::Helsinki-NLP/opus-mt-hi-en",
            model_id="Helsinki-NLP/opus-mt-hi-en",
            display_name="OPUS-MT Hindi -> EN",
            pipeline_task="translation",
            supported_languages=("hi",),
            base_role_rank=1,
            speed_tier=0,
            quality_tier=0,
            notes="Dedicated Hindi-English MarianMT translator",
        ),
        RoutingCandidateSpec(
            model_key="lab::translation::Helsinki-NLP/opus-mt-mr-en",
            model_id="Helsinki-NLP/opus-mt-mr-en",
            display_name="OPUS-MT Marathi -> EN",
            pipeline_task="translation",
            supported_languages=("mr",),
            base_role_rank=1,
            speed_tier=0,
            quality_tier=0,
            notes="Dedicated Marathi-English MarianMT translator",
        ),
    ],
}


def validate_routing_strategy(strategy: Optional[str]) -> str:
    """Validate routing strategy name and normalize default to Balanced."""
    if not strategy:
        return DEFAULT_ROUTING_STRATEGY
    clean = strategy.strip()
    if clean not in ROUTING_STRATEGIES:
        raise ValueError(
            f"Unsupported routing strategy '{strategy}'. "
            f"Choose one of: {', '.join(ROUTING_STRATEGIES)}."
        )
    return clean


def detect_hardware_context(manager: Any) -> Dict[str, Any]:
    """Inspect current CPU/GPU availability and free physical RAM cleanly."""
    cuda_ok = False
    try:
        if hasattr(manager, "is_cuda_available"):
            cuda_ok = bool(manager.is_cuda_available())
    except Exception:
        cuda_ok = False
    avail_ram = _available_ram_mb()
    allow_cuda = bool(getattr(manager, "_allow_cuda", False))
    return {
        "cuda_available": cuda_ok,
        "allow_cuda": allow_cuda,
        "preferred_device": "cuda" if (cuda_ok and allow_cuda) else "cpu",
        "available_ram_mb": round(float(avail_ram), 1) if avail_ram is not None else None,
    }


def _candidate_live_state(manager: Any, spec: RoutingCandidateSpec) -> Dict[str, Any]:
    """Inspect ModelManager registry state safely even when given lightweight mocks."""
    if not hasattr(manager, "list_models"):
        return {
            "registered": True,
            "is_loaded": False,
            "device": "cpu",
            "weights_memory_mb": None,
            "load_time_ms": None,
        }
    try:
        models = manager.list_models(include_experimental=True)
    except TypeError:
        models = manager.list_models()

    by_key = {m.get("key"): m for m in models if isinstance(m, dict)}
    by_id = {m.get("model_id"): m for m in models if isinstance(m, dict)}
    entry = by_key.get(spec.model_key) or by_id.get(spec.model_id)
    if not entry:
        can_reg = hasattr(manager, "register_experimental_model")
        return {
            "registered": False,
            "can_lazy_register": can_reg,
            "is_loaded": False,
            "device": "unloaded",
            "weights_memory_mb": None,
            "load_time_ms": None,
        }
    return {
        "registered": True,
        "can_lazy_register": True,
        "model_key": entry.get("key", spec.model_key),
        "is_loaded": entry.get("status") == "Loaded",
        "device": entry.get("device", "unloaded"),
        "weights_memory_mb": entry.get("weights_memory_mb"),
        "load_time_ms": entry.get("load_time_ms"),
    }


def evaluate_routing_candidates(
    task: str,
    language_code: str,
    strategy: str,
    manager: Any,
    runtime_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    benchmark_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    session_failures: Optional[Dict[str, Dict[str, Any]]] = None,
    cooldown_seconds: float = ROUTING_FAILURE_COOLDOWN_SECONDS,
) -> Dict[str, Any]:
    """Rank eligible models dynamically using strategy, language, measured stats, hardware, and failures."""
    norm_strategy = validate_routing_strategy(strategy)
    if task not in TASK_CANDIDATES:
        raise ValueError(f"Unsupported analysis task: {task}")

    hw = detect_hardware_context(manager)
    rt_stats = runtime_stats or {}
    bm_stats = benchmark_stats or {}
    sess_fail = session_failures or {}
    now = time.time()

    candidates_raw = [
        c for c in TASK_CANDIDATES[task] if language_code in c.supported_languages
    ]
    if not candidates_raw:
        # Cross-lingual last-resort candidates if no native-language model exists
        candidates_raw = list(TASK_CANDIDATES[task])

    evaluated: List[Dict[str, Any]] = []
    for spec in candidates_raw:
        live = _candidate_live_state(manager, spec)
        resolved_key = live.get("model_key", spec.model_key)
        base_eval = MEASURED_BASELINE_EVALUATIONS.get(spec.model_id, {})
        bm_entry = bm_stats.get(spec.model_id, {})
        rt_entry = rt_stats.get(spec.model_id, {})
        fail_rec = sess_fail.get(spec.model_id, {})

        is_native_lang = language_code in spec.supported_languages
        lang_penalty = 0 if is_native_lang else 1

        # Combine live Model Lab / DB benchmark measurements with baseline measurements
        task_lang_eval = (base_eval.get("metrics_by_task_lang") or {}).get(
            (task, language_code), {}
        )
        measured_acc = bm_entry.get("accuracy")
        if measured_acc is None:
            measured_acc = task_lang_eval.get("accuracy")
        measured_f1 = bm_entry.get("macro_f1")
        if measured_f1 is None:
            measured_f1 = task_lang_eval.get("macro_f1")

        live_lat = rt_entry.get("avg_latency_ms")
        bench_lat = base_eval.get("warm_latency_ms")
        eff_latency_ms = live_lat if live_lat is not None else bench_lat

        weights_mb = live.get("weights_memory_mb") or base_eval.get("approx_weights_mb")
        additional_mem_mb = 0.0 if live["is_loaded"] else float(weights_mb or 0.0)

        db_recent_failures = int(rt_entry.get("consecutive_failures") or 0)
        sess_fail_count = int(fail_rec.get("count") or 0)
        last_fail_ts = float(fail_rec.get("last_failed_at") or 0.0)
        cooldown_active = bool(
            sess_fail_count > 0 and (now - last_fail_ts) <= cooldown_seconds
        ) or db_recent_failures > 0
        total_failures = max(sess_fail_count, db_recent_failures) + int(
            rt_entry.get("failed_calls") or 0
        )

        # Hardware / RAM feasibility check
        avail_ram = hw.get("available_ram_mb")
        ram_tight = bool(
            not live["is_loaded"]
            and avail_ram is not None
            and weights_mb is not None
            and (float(weights_mb) * 1.35 > float(avail_ram))
        )
        available = bool(
            (live["registered"] or live.get("can_lazy_register", True)) and not ram_tight
        )

        evaluated.append(
            {
                "model_key": resolved_key,
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "pipeline_task": spec.pipeline_task,
                "native_language_match": is_native_lang,
                "lang_penalty": lang_penalty,
                "base_role_rank": spec.base_role_rank,
                "speed_tier": spec.speed_tier,
                "quality_tier": spec.quality_tier,
                "available": available,
                "ram_tight": ram_tight,
                "is_loaded": bool(live["is_loaded"]),
                "device": live["device"],
                "measured_accuracy": round(float(measured_acc), 4)
                if measured_acc is not None
                else None,
                "measured_macro_f1": round(float(measured_f1), 4)
                if measured_f1 is not None
                else None,
                "effective_latency_ms": round(float(eff_latency_ms), 2)
                if eff_latency_ms is not None
                else None,
                "estimated_memory_mb": round(float(weights_mb), 1)
                if weights_mb is not None
                else None,
                "additional_memory_mb": round(float(additional_mem_mb), 1),
                "cooldown_active": cooldown_active,
                "recent_failures": int(max(sess_fail_count, db_recent_failures)),
                "historical_failures": int(rt_entry.get("failed_calls") or 0),
                "eval_source": bm_entry.get("source")
                or base_eval.get("eval_source")
                or spec.notes,
                "notes": spec.notes,
            }
        )

    def _sort_key(item: Dict[str, Any]) -> Tuple[Any, ...]:
        unavail_rank = 0 if item["available"] else 1
        unhealthy_rank = 1 if item["cooldown_active"] else 0
        lang_rank = item["lang_penalty"]
        # Quality metric: prefer measured macro_f1 / accuracy, negative for descending sort
        perf_val = (
            item["measured_macro_f1"]
            if item["measured_macro_f1"] is not None
            else (item["measured_accuracy"] if item["measured_accuracy"] is not None else -1.0)
        )
        lat_val = (
            item["effective_latency_ms"]
            if item["effective_latency_ms"] is not None
            else (item["speed_tier"] * 1000.0 + 5000.0)
        )
        cached_bonus = 0 if item["is_loaded"] else 1

        if norm_strategy == "Accuracy First":
            return (
                unavail_rank,
                unhealthy_rank,
                lang_rank,
                -perf_val,
                item["quality_tier"],
                item["base_role_rank"],
            )
        if norm_strategy == "Speed First":
            return (
                unavail_rank,
                unhealthy_rank,
                lang_rank,
                lat_val,
                cached_bonus,
                item["speed_tier"],
                item["base_role_rank"],
            )
        if norm_strategy == "Resource Efficient":
            mem_cost = item["additional_memory_mb"]
            total_mem = item["estimated_memory_mb"] or 9999.0
            return (
                unavail_rank,
                unhealthy_rank,
                lang_rank,
                mem_cost,
                total_mem,
                item["speed_tier"],
                item["base_role_rank"],
            )
        # Balanced (default): healthy native primary, honoring live cache & measured quality
        heavy_cpu_penalty = (
            1
            if (
                not hw["preferred_device"].startswith("cuda")
                and (item["estimated_memory_mb"] or 0.0) > 800.0
                and language_code == "en"
            )
            else 0
        )
        return (
            unavail_rank,
            unhealthy_rank,
            lang_rank,
            heavy_cpu_penalty,
            item["base_role_rank"],
            -perf_val,
            cached_bonus,
            lat_val,
        )

    ranked = sorted(evaluated, key=_sort_key)
    selected = ranked[0]
    reason = _build_selection_reason(
        selected=selected,
        ranked=ranked,
        task=task,
        language_code=language_code,
        strategy=norm_strategy,
        hardware=hw,
    )
    return {
        "task": task,
        "language_code": language_code,
        "routing_strategy": norm_strategy,
        "hardware": hw,
        "selected": selected,
        "alternatives": ranked[1:],
        "ranked_candidates": ranked,
        "selection_reason": reason,
    }


def _build_selection_reason(
    selected: Dict[str, Any],
    ranked: List[Dict[str, Any]],
    task: str,
    language_code: str,
    strategy: str,
    hardware: Dict[str, Any],
) -> str:
    """Compose a factual, evidence-backed routing explanation referencing measured data only."""
    parts: List[str] = [
        f"Strategy '{strategy}' chose {selected['model_id']} for {task} ({language_code})"
    ]
    bypassed = [
        c
        for c in ranked[1:]
        if c["cooldown_active"] and c["base_role_rank"] <= selected["base_role_rank"]
    ]
    if bypassed:
        b = bypassed[0]
        parts.append(
            f"bypassed unhealthy candidate {b['model_id']} ({b['recent_failures']} recent failure(s))"
        )

    ram_skipped = [c for c in ranked[1:] if c.get("ram_tight")]
    if ram_skipped:
        parts.append(
            f"avoided {ram_skipped[0]['model_id']} due to tight RAM ({hardware.get('available_ram_mb')} MB free)"
        )

    if selected["measured_macro_f1"] is not None:
        parts.append(f"measured Macro F1 {selected['measured_macro_f1']:.4f}")
    elif selected["measured_accuracy"] is not None:
        parts.append(f"measured Accuracy {selected['measured_accuracy']:.4f}")
    else:
        parts.append("architecture/role match (no held-out benchmark recorded yet)")

    if selected["effective_latency_ms"] is not None:
        parts.append(f"measured avg latency {selected['effective_latency_ms']:.1f} ms")

    if selected["is_loaded"]:
        parts.append(f"already cached on {selected['device']} (0 MB extra load)")
    elif selected["estimated_memory_mb"] is not None:
        parts.append(
            f"target hardware {hardware['preferred_device']} (~{selected['estimated_memory_mb']:.1f} MB weights)"
        )
    else:
        parts.append(f"target hardware {hardware['preferred_device']}")

    return "; ".join(parts) + "."


def ensure_candidate_registered(manager: Any, candidate: Dict[str, Any]) -> str:
    """Ensure selected candidate model is registered in ModelManager without polluting production slots."""
    key = candidate["model_key"]
    registry = getattr(manager, "_registry", None)
    if isinstance(registry, dict) and key in registry:
        return key
    if hasattr(manager, "register_experimental_model"):
        try:
            entry = manager.register_experimental_model(
                model_id=candidate["model_id"],
                task=candidate["pipeline_task"],
                display_name=candidate.get("display_name"),
                description=candidate.get("notes") or None,
            )
            return entry.key
        except Exception:
            return key
    return key


def execute_routed_prediction(
    manager: Any,
    plan: Dict[str, Any],
    predict_args: Tuple[Any, ...],
    predict_kwargs_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    on_failure: Optional[Callable[[Dict[str, Any], Exception], None]] = None,
) -> Dict[str, Any]:
    """Execute prediction using the top planned model and transparently fall back on errors."""
    ranked = plan["ranked_candidates"]
    preferred = ranked[0]
    fallback_events: List[Dict[str, Any]] = []
    t_total = time.perf_counter()

    for idx, candidate in enumerate(ranked):
        run_key = ensure_candidate_registered(manager, candidate)
        kwargs = predict_kwargs_fn(candidate)
        try:
            res = manager.predict(run_key, *predict_args, **kwargs)
            actual_latency_ms = float(res.get("inference_time_ms") or 0.0)
            load_ms = float(res.get("load_time_ms") or 0.0)
            fallback_triggered = idx > 0
            reason = plan["selection_reason"]
            if fallback_triggered:
                reason = (
                    f"Fallback triggered: preferred {preferred['model_id']} failed "
                    f"({fallback_events[-1]['error']}); executed fallback {candidate['model_id']}."
                )
            return {
                "output": res["output"],
                "model_id": res.get("model_id", candidate["model_id"]),
                "model_revision": res.get("model_revision", ""),
                "model_key": run_key,
                "pipeline_task": candidate["pipeline_task"],
                "preferred_model_id": preferred["model_id"],
                "routing_strategy": plan["routing_strategy"],
                "selection_reason": reason,
                "alternative_models": [c for c in ranked if c["model_id"] != candidate["model_id"]],
                "fallback_triggered": fallback_triggered,
                "fallback_events": fallback_events,
                "hardware": plan["hardware"],
                "load_time_ms": load_ms,
                "inference_time_ms": actual_latency_ms
                or round((time.perf_counter() - t_total) * 1000.0, 2),
            }
        except (
            ModelLoadError,
            ModelInferenceError,
            ModelCompatibilityError,
            KeyError,
            RuntimeError,
            OSError,
        ) as exc:
            err_msg = str(exc)
            if on_failure is not None:
                on_failure(candidate, exc)
            fallback_events.append(
                {
                    "task": plan["task"],
                    "language_code": plan["language_code"],
                    "from_model_id": candidate["model_id"],
                    "from_key": run_key,
                    "error": err_msg,
                }
            )
            continue

    raise ModelInferenceError(
        f"All routing candidates failed for task '{plan['task']}' ({plan['language_code']}): "
        + "; ".join(f"{e['from_model_id']}: {e['error']}" for e in fallback_events)
    )
