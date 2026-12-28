"""Knowledge Base parsing, chunking, embedding cache, semantic retrieval, and grounded drafting."""

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    ALL_CATEGORIES,
    CATEGORIES,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_VERSION,
    KB_CHUNK_MAX_CHARS,
    KB_CHUNK_OVERLAP_CHARS,
    KB_MIN_SIMILARITY_THRESHOLD,
    KB_RELIABLE_THRESHOLD,
    KB_TOP_K,
)
from core.model_manager import ModelManager
from core.similarity import cosine_similarity
from database.sqlite_store import SQLiteStore


@dataclass
class ParsedKBEntry:
    """Normalized document extracted from TXT, Markdown, or CSV upload."""

    title: str
    source_filename: str
    file_type: str
    category: str
    raw_content: str
    chunks: List[str]


@dataclass
class KBRetrievalResult:
    """Structured result from the Knowledge Base retrieval pipeline."""

    query_text: str
    predicted_category: Optional[str]
    matches: List[Dict[str, Any]]
    sufficient_info: bool
    insufficiency_reason: str
    draft_response: str
    supporting_sources: List[str]


def _normalize_category(raw_cat: str, fallback: str) -> str:
    cleaned = (raw_cat or "").strip()
    if cleaned in ALL_CATEGORIES:
        return cleaned
    lowered = cleaned.lower()
    for cat in ALL_CATEGORIES:
        if cat.lower() == lowered or (lowered and lowered in cat.lower()):
            return cat
    return fallback if fallback in ALL_CATEGORIES else CATEGORIES[-1]


def chunk_text(
    text: str,
    max_chars: int = KB_CHUNK_MAX_CHARS,
    overlap: int = KB_CHUNK_OVERLAP_CHARS,
) -> List[str]:
    """Split text into clean, overlapping excerpts along paragraph/sentence boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    current = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(para):
                end = min(len(para), start + max_chars)
                chunks.append(para[start:end].strip())
                if end >= len(para):
                    break
                start = max(0, end - overlap)
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current.strip())
            current = para

    if current:
        chunks.append(current.strip())
    return chunks


def _chunk_markdown_sections(text: str) -> List[str]:
    """Split Markdown by headings first, then chunk long sections cleanly."""
    sections = re.split(r"(?=^#{1,3}\s+)", text.strip(), flags=re.MULTILINE)
    chunks: List[str] = []
    for sec in sections:
        sec_clean = sec.strip()
        if sec_clean:
            chunks.extend(chunk_text(sec_clean))
    return chunks


def parse_kb_upload(
    filename: str,
    raw_bytes: bytes,
    default_category: str = "General Inquiry",
) -> List[ParsedKBEntry]:
    """Parse uploaded TXT, Markdown, or CSV FAQ bytes into structured KB documents."""
    if not filename or not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in (".txt", ".md", ".markdown", ".csv"):
        raise ValueError("Unsupported file type. Upload .txt, .md, or .csv files only.")

    try:
        decoded = raw_bytes.decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise ValueError("File must be valid UTF-8 text.") from exc

    if not decoded:
        raise ValueError("Uploaded file contains no readable text.")

    safe_cat = _normalize_category(default_category, "General Inquiry")
    base_title = Path(filename).stem.replace("_", " ").replace("-", " ").strip() or filename

    if ext == ".txt":
        chunks = chunk_text(decoded)
        if not chunks:
            raise ValueError("TXT file has no extractable text.")
        return [
            ParsedKBEntry(
                title=base_title,
                source_filename=filename,
                file_type="txt",
                category=safe_cat,
                raw_content=decoded,
                chunks=chunks,
            )
        ]

    if ext in (".md", ".markdown"):
        chunks = _chunk_markdown_sections(decoded)
        first_heading = re.search(r"^#\s+(.+)$", decoded, flags=re.MULTILINE)
        title = first_heading.group(1).strip() if first_heading else base_title
        return [
            ParsedKBEntry(
                title=title,
                source_filename=filename,
                file_type="md",
                category=safe_cat,
                raw_content=decoded,
                chunks=chunks,
            )
        ]

    # CSV FAQ collection
    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise ValueError("CSV file is missing a header row.")

    norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f}
    q_col = next(
        (norm_fields[k] for k in ("question", "title", "topic", "subject", "query") if k in norm_fields),
        None,
    )
    a_col = next(
        (norm_fields[k] for k in ("answer", "content", "body", "solution", "response", "text") if k in norm_fields),
        None,
    )
    cat_col = next((norm_fields[k] for k in ("category", "department", "tag") if k in norm_fields), None)

    if not q_col or not a_col:
        raise ValueError(
            "CSV FAQ files must include 'question' (or 'title') and 'answer' (or 'content') columns."
        )

    entries: List[ParsedKBEntry] = []
    for row in reader:
        q_val = (row.get(q_col) or "").strip()
        a_val = (row.get(a_col) or "").strip()
        if not q_val or not a_val:
            continue
        row_cat = _normalize_category(row.get(cat_col, "") if cat_col else "", safe_cat)
        combined = f"{q_val}\n\n{a_val}"
        entries.append(
            ParsedKBEntry(
                title=q_val[:120],
                source_filename=filename,
                file_type="csv",
                category=row_cat,
                raw_content=combined,
                chunks=chunk_text(combined),
            )
        )

    if not entries:
        raise ValueError("CSV file contained no valid FAQ rows.")
    return entries


def build_grounded_draft(
    matches: List[Dict[str, Any]],
    reliable_threshold: float = KB_RELIABLE_THRESHOLD,
) -> Tuple[bool, str, str, List[str]]:
    """Build a strictly grounded draft response from retrieved KB excerpts, or flag insufficiency."""
    if not matches:
        return (
            False,
            "No knowledge-base entries matched the minimum similarity threshold. Insufficient information to draft a grounded response.",
            "",
            [],
        )

    top_score = float(matches[0]["similarity_score"])
    if top_score < reliable_threshold:
        return (
            False,
            (
                f"Top KB match score ({top_score:.3f}) is below the reliability threshold ({reliable_threshold:.2f}). "
                "Information is only partially related; review excerpts manually instead of relying on an automated draft."
            ),
            "",
            [],
        )

    reliable_items = [m for m in matches if float(m["similarity_score"]) >= reliable_threshold]
    bullets: List[str] = []
    sources: List[str] = []
    for item in reliable_items:
        src_label = f"{item['title']} ({item['source_filename']})"
        if src_label not in sources:
            sources.append(src_label)
        excerpt_clean = " ".join(item["excerpt"].split())
        bullets.append(f"- {excerpt_clean} [Source: {src_label}]")

    draft = (
        "Hello,\n\n"
        "Thank you for reaching out to Swapdel Support. Based on our documented policies:\n\n"
        + "\n".join(bullets)
        + "\n\nPlease let us know if you need any further assistance."
    )
    return True, "", draft, sources


class KnowledgeBaseEngine:
    """Manages KB indexing, query/chunk embedding caching, and grounded retrieval."""

    def __init__(self, manager: ModelManager, store: SQLiteStore) -> None:
        self._manager = manager
        self._store = store
        self._query_cache: Dict[Tuple[str, str, str], List[float]] = {}
        self._chunk_cache: Optional[List[Dict[str, Any]]] = None
        self._chunk_cache_spec: Optional[Tuple[str, str]] = None

    def invalidate_cache(self) -> None:
        """Clear cached KB chunk embeddings after document uploads, edits, or deletions."""
        self._chunk_cache = None
        self._chunk_cache_spec = None

    def _embed_text(self, text: str, bypass_cache: bool = False) -> List[float]:
        # Key by SHA-256 digest so customer text strings are never held in shared singleton RAM
        digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
        cache_key = (EMBEDDING_MODEL_ID, EMBEDDING_MODEL_VERSION, digest)
        if not bypass_cache and cache_key in self._query_cache:
            return self._query_cache[cache_key]

        res = self._manager.predict("embedding", text)
        vec = [float(x) for x in res["output"]]
        if len(self._query_cache) >= 256:
            self._query_cache.clear()
        self._query_cache[cache_key] = vec
        return vec

    def _load_cached_chunks(self) -> List[Dict[str, Any]]:
        spec = (EMBEDDING_MODEL_ID, EMBEDDING_MODEL_VERSION)
        if self._chunk_cache is not None and self._chunk_cache_spec == spec:
            return self._chunk_cache

        rows = self._store.list_kb_chunks(
            model_id=EMBEDDING_MODEL_ID, model_version=EMBEDDING_MODEL_VERSION
        )
        parsed: List[Dict[str, Any]] = []
        for row in rows:
            parsed.append(
                {
                    **row,
                    "embedding": json.loads(row["embedding_json"]),
                }
            )
        self._chunk_cache = parsed
        self._chunk_cache_spec = spec
        return parsed

    def index_parsed_entries(self, entries: List[ParsedKBEntry]) -> List[int]:
        """Store and embed parsed KB documents into SQLite."""
        doc_ids: List[int] = []
        for entry in entries:
            content_hash = hashlib.sha256(entry.raw_content.encode("utf-8")).hexdigest()
            doc_id = self._store.insert_kb_document(
                title=entry.title,
                source_filename=entry.source_filename,
                file_type=entry.file_type,
                category=entry.category,
                raw_content=entry.raw_content,
                content_hash=content_hash,
            )
            chunk_records = []
            for idx, excerpt in enumerate(entry.chunks):
                vec = self._embed_text(excerpt)
                chunk_records.append(
                    {
                        "chunk_index": idx,
                        "title": entry.title,
                        "category": entry.category,
                        "source_filename": entry.source_filename,
                        "excerpt": excerpt,
                        "model_id": EMBEDDING_MODEL_ID,
                        "model_version": EMBEDDING_MODEL_VERSION,
                        "embedding": vec,
                    }
                )
            self._store.replace_kb_chunks(doc_id, chunk_records)
            doc_ids.append(doc_id)

        self.invalidate_cache()
        return doc_ids

    def reindex_all(self) -> int:
        """Regenerate embeddings for all stored KB documents using the active embedding model."""
        self._query_cache.clear()
        docs = self._store.list_kb_documents()
        reindexed = 0
        for meta in docs:
            full_doc = self._store.get_kb_document(int(meta["id"]))
            if not full_doc:
                continue
            chunks = (
                _chunk_markdown_sections(full_doc["raw_content"])
                if full_doc["file_type"] == "md"
                else chunk_text(full_doc["raw_content"])
            )
            chunk_records = []
            for idx, excerpt in enumerate(chunks):
                vec = self._embed_text(excerpt, bypass_cache=True)
                chunk_records.append(
                    {
                        "chunk_index": idx,
                        "title": full_doc["title"],
                        "category": full_doc["category"],
                        "source_filename": full_doc["source_filename"],
                        "excerpt": excerpt,
                        "model_id": EMBEDDING_MODEL_ID,
                        "model_version": EMBEDDING_MODEL_VERSION,
                        "embedding": vec,
                    }
                )
            self._store.replace_kb_chunks(int(full_doc["id"]), chunk_records)
            reindexed += 1

        self.invalidate_cache()
        return reindexed

    def retrieve(
        self,
        query_text: str,
        predicted_category: Optional[str] = None,
        top_k: int = KB_TOP_K,
        min_score: float = KB_MIN_SIMILARITY_THRESHOLD,
        reliable_threshold: float = KB_RELIABLE_THRESHOLD,
    ) -> KBRetrievalResult:
        """Run semantic search over indexed KB chunks and build an optional grounded draft."""
        cleaned = (query_text or "").strip()
        if not cleaned:
            return KBRetrievalResult(
                query_text="",
                predicted_category=predicted_category,
                matches=[],
                sufficient_info=False,
                insufficiency_reason="Query text is empty.",
                draft_response="",
                supporting_sources=[],
            )

        chunks = self._load_cached_chunks()
        if not chunks:
            return KBRetrievalResult(
                query_text=cleaned,
                predicted_category=predicted_category,
                matches=[],
                sufficient_info=False,
                insufficiency_reason="Knowledge Base is empty. Upload documents in Knowledge Base to enable solutions.",
                draft_response="",
                supporting_sources=[],
            )

        q_vec = self._embed_text(cleaned)
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ch in chunks:
            raw_sim = cosine_similarity(q_vec, ch["embedding"])
            if raw_sim < min_score:
                continue
            cat_match = bool(predicted_category and ch["category"] == predicted_category)
            # Small tie-break for category alignment while reporting raw cosine similarity unchanged
            rank_score = raw_sim + (0.03 if cat_match else 0.0)
            scored.append(
                (
                    rank_score,
                    {
                        "doc_id": int(ch["doc_id"]),
                        "chunk_id": int(ch["id"]),
                        "title": ch["title"],
                        "category": ch["category"],
                        "category_match": cat_match,
                        "source_filename": ch["source_filename"],
                        "excerpt": ch["excerpt"],
                        "similarity_score": round(float(raw_sim), 4),
                    },
                )
            )

        scored.sort(key=lambda pair: (pair[0], pair[1]["similarity_score"]), reverse=True)

        # Keep highest-scoring chunk per document first so top-3 represent diverse solutions
        seen_docs: set[int] = set()
        top_matches: List[Dict[str, Any]] = []
        for _, item in scored:
            if item["doc_id"] in seen_docs:
                continue
            seen_docs.add(item["doc_id"])
            top_matches.append(item)
            if len(top_matches) >= top_k:
                break

        sufficient, reason, draft, sources = build_grounded_draft(
            top_matches, reliable_threshold=reliable_threshold
        )

        return KBRetrievalResult(
            query_text=cleaned,
            predicted_category=predicted_category,
            matches=top_matches,
            sufficient_info=sufficient,
            insufficiency_reason=reason,
            draft_response=draft,
            supporting_sources=sources,
        )
