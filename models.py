"""Pydantic models: the data contracts between pipeline stages.

Validation happens when JSON is loaded, so a corrupted or hand-edited file fails
loudly here instead of causing a confusing error three stages later.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class VideoInfo(BaseModel):
    video_id: str
    source_path: str
    sha: str = Field(description="Short content fingerprint (first 4 MB + size)")
    duration_s: float = Field(gt=0)
    fps: float = Field(gt=0)
    frame_count: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class FrameRecord(BaseModel):
    video_id: str
    index: int = Field(ge=0, description="Position in this video's extracted sequence")
    filename: str
    frame_path: str = Field(description="Path relative to the video's processed folder")
    timestamp: float = Field(ge=0, description="Seconds from video start")


class ProcessSummary(BaseModel):
    video_id: str
    status: str
    interval_s: float
    strategy: str
    strategy_params: dict = {}
    n_extracted: int
    n_selected: int
    reduction_pct: float
    n_unreadable: int = 0
    timings_s: dict[str, float] = {}
    cached: bool = False
