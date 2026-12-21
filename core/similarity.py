"""Semantic similarity computation for duplicate ticket detection."""

import json
import math
from typing import Any, Dict, List, Optional, Sequence

from config.settings import SIMILARITY_THRESHOLD, TOP_SIMILAR_LIMIT


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1, 1] (geometric similarity, not a probability)."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


def rank_similar_tickets(
    query_embedding: Sequence[float],
    stored_records: List[Dict[str, Any]],
    exclude_ticket_id: Optional[int] = None,
    threshold: float = SIMILARITY_THRESHOLD,
    limit: int = TOP_SIMILAR_LIMIT,
) -> List[Dict[str, Any]]:
    """Return top-K most similar existing tickets above threshold, never comparing self."""
    if not query_embedding or not stored_records:
        return []

    matches: List[Dict[str, Any]] = []
    for row in stored_records:
        tid = int(row["ticket_id"])
        if exclude_ticket_id is not None and tid == exclude_ticket_id:
            continue

        raw_vec = row.get("embedding")
        if raw_vec is None and row.get("embedding_json"):
            raw_vec = json.loads(row["embedding_json"])
        if not raw_vec:
            continue

        score = cosine_similarity(query_embedding, raw_vec)
        if score >= threshold:
            matches.append(
                {
                    "ticket_id": tid,
                    "original_message": row["original_message"],
                    "similarity_score": round(float(score), 4),
                    "category": row.get("final_category") or row["predicted_category"],
                    "department": row["assigned_department"],
                    "ticket_status": row["ticket_status"],
                    "model_id": row.get("model_id", ""),
                    "model_version": row.get("model_version", ""),
                }
            )

    matches.sort(key=lambda item: item["similarity_score"], reverse=True)
    return matches[:limit]
