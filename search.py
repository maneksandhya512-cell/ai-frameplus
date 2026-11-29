"""Natural-language search over indexed frames (Feature 5).

Ranking = weighted blend of two signals, both computed over the candidate frames:
    clip   cosine similarity between the query text and the frame image (CLIP)
    text   BM25 keyword score between the query and the frame's OCR text
    score  = alpha * clip_norm + (1 - alpha) * text_norm
alpha=1 is CLIP only, alpha=0 is OCR keywords only. Each signal is scaled to [0,1]
within the candidate set so they are comparable. alpha is NOT tuned: use
`evaluate` (which compares alphas) before trusting any default.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from framepulse import config
from framepulse.index import get_collection
from framepulse.text import BM25, content_tokens


@dataclass
class SearchResult:
    video_id: str
    index: int
    timestamp: float
    frame_path: str  # relative to the data dir
    score: float
    clip_score: float  # raw cosine similarity
    text_score: float  # raw BM25
    text: str

    def abs_path(self, data_dir: Path | None = None) -> Path:
        return (data_dir or config.get_data_dir()) / self.frame_path


def _minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def search(
    query: str,
    video_id: str | None = None,
    top_k: int = 10,
    alpha: float = 0.5,
    allowed_indices: set[int] | None = None,
    data_dir: Path | None = None,
    embedder=None,
) -> list[SearchResult]:
    """Rank frames for `query`.

    allowed_indices restricts results to those frame indices of `video_id`; the
    evaluation uses it to simulate "what if we had only indexed the filtered frames".
    """
    if not query.strip():
        return []
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if allowed_indices is not None and video_id is None:
        raise ValueError("allowed_indices requires video_id")
    if allowed_indices is not None and not allowed_indices:
        return []

    col = get_collection(data_dir)
    clauses = []
    if video_id:
        clauses.append({"video_id": video_id})
    if allowed_indices is not None:
        clauses.append({"index": {"$in": sorted(allowed_indices)}})
    where = None if not clauses else (clauses[0] if len(clauses) == 1 else {"$and": clauses})

    n = len(col.get(where=where, include=[])["ids"]) if where else col.count()
    if n == 0:
        return []

    if embedder is None:
        from framepulse.embeddings import get_embedder

        embedder = get_embedder()
    qvec = embedder.embed_texts([query])[0].tolist()
    res = col.query(
        query_embeddings=[qvec],
        n_results=n,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    docs, metas, dists = res["documents"][0], res["metadatas"][0], res["distances"][0]
    clip_raw = [1.0 - d for d in dists]  # cosine distance -> cosine similarity

    bm25 = BM25([content_tokens(d or "") for d in docs])
    text_raw = bm25.score(content_tokens(query))

    clip_n, text_n = _minmax(clip_raw), _minmax(text_raw)
    fused = [alpha * c + (1 - alpha) * t for c, t in zip(clip_n, text_n)]
    order = sorted(range(len(docs)), key=lambda i: (-fused[i], metas[i]["timestamp"]))[:top_k]
    return [
        SearchResult(
            video_id=metas[i]["video_id"],
            index=int(metas[i]["index"]),
            timestamp=float(metas[i]["timestamp"]),
            frame_path=metas[i]["frame_path"],
            score=round(fused[i], 4),
            clip_score=round(clip_raw[i], 4),
            text_score=round(text_raw[i], 4),
            text=docs[i] or "",
        )
        for i in order
    ]


def format_timestamp(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:d}:{s % 60:02d}"
