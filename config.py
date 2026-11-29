"""Paths and settings. One place, so no script hard-codes a folder.

Layout (all under DATA_DIR, default <project>/data):
    raw/<video file>                    original videos (never modified or deleted)
    processed/<video_id>/frames/*.jpg   extracted frames
    processed/<video_id>/metadata.json  one record per extracted frame
    processed/<video_id>/info.json      video facts (duration, fps ...)
    processed/<video_id>/ocr.json       OCR cache  (filename -> text)
    processed/<video_id>/embeddings.npz CLIP cache (filename -> vector)
    processed/<video_id>/state.json     what has been done (resume / skip logic)
    chroma/                             ChromaDB persistent index
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
CLIP_MODEL = os.environ.get("FRAMEPULSE_CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED = os.environ.get("FRAMEPULSE_CLIP_PRETRAINED", "laion2b_s34b_b79k")
COLLECTION_NAME = "frames"


def get_data_dir() -> Path:
    # Read at call time so tests can point FRAMEPULSE_DATA at a temp folder.
    return Path(os.environ.get("FRAMEPULSE_DATA", PROJECT_ROOT / "data"))


def raw_dir(data_dir: Path | None = None) -> Path:
    return (data_dir or get_data_dir()) / "raw"


def processed_dir(data_dir: Path | None = None) -> Path:
    return (data_dir or get_data_dir()) / "processed"


def video_dir(video_id: str, data_dir: Path | None = None) -> Path:
    return processed_dir(data_dir) / video_id


def chroma_dir(data_dir: Path | None = None) -> Path:
    return (data_dir or get_data_dir()) / "chroma"
