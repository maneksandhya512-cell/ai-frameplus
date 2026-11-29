"""ChromaDB persistence: one collection holding every indexed frame (Feature 5/6).

Each Chroma item = one frame:
    id        "<video_id>:<index>"
    embedding the CLIP image vector
    document  the OCR text
    metadata  video_id, index, filename, frame_path (relative to data dir), timestamp
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from framepulse import config
from framepulse.models import FrameRecord


def get_collection(data_dir: Path | None = None):
    import chromadb

    path = config.chroma_dir(data_dir)
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path))
    return client.get_or_create_collection(
        config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def delete_video(video_id: str, data_dir: Path | None = None) -> None:
    get_collection(data_dir).delete(where={"video_id": video_id})


def index_frames(
    video_id: str,
    records: list[FrameRecord],
    vectors: dict[str, np.ndarray],
    ocr: dict[str, dict],
    data_dir: Path | None = None,
    batch: int = 256,
) -> int:
    """Replace this video's entries with `records` (only those that have a vector)."""
    col = get_collection(data_dir)
    col.delete(where={"video_id": video_id})  # idempotent: re-indexing never duplicates
    usable = [r for r in records if r.filename in vectors]
    for s in range(0, len(usable), batch):
        part = usable[s:s + batch]
        col.upsert(
            ids=[f"{video_id}:{r.index}" for r in part],
            embeddings=[vectors[r.filename].tolist() for r in part],
            documents=[(ocr.get(r.filename, {}).get("text") or "") for r in part],
            metadatas=[
                {
                    "video_id": video_id,
                    "index": r.index,
                    "filename": r.filename,
                    "frame_path": f"processed/{video_id}/{r.frame_path}",
                    "timestamp": float(r.timestamp),
                }
                for r in part
            ],
        )
    return len(usable)


def indexed_count(video_id: str | None = None, data_dir: Path | None = None) -> int:
    col = get_collection(data_dir)
    if video_id is None:
        return col.count()
    return len(col.get(where={"video_id": video_id}, include=[])["ids"])
