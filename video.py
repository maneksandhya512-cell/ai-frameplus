"""Video validation and frame extraction (Features 1 and 2)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Callable

import cv2

from framepulse import config
from framepulse.models import FrameRecord, VideoInfo

Progress = Callable[[str, int, int], None]


class VideoError(Exception):
    """The file is missing, unsupported, or cannot be decoded."""


def fingerprint(path: Path) -> str:
    """Cheap content fingerprint: hashes the first 4 MB plus the file size.

    Used to tell two different videos that share a filename apart.
    """
    h = hashlib.sha256()
    h.update(str(path.stat().st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(4 * 1024 * 1024))
    return h.hexdigest()[:12]


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "video"


def make_video_id(path: Path, data_dir: Path | None = None) -> str:
    """Stable ID from the filename; add a hash suffix only on a real collision."""
    slug = slugify(path.stem)
    info_file = config.video_dir(slug, data_dir) / "info.json"
    if info_file.exists():
        try:
            existing = json.loads(info_file.read_text(encoding="utf-8"))
            if existing.get("sha") != fingerprint(path):
                return f"{slug}-{fingerprint(path)[:6]}"
        except (json.JSONDecodeError, OSError):
            pass
    return slug


def probe_video(path: Path, video_id: str = "unassigned") -> VideoInfo:
    """Validate the file and read duration / FPS / frame count / size."""
    path = Path(path)
    if not path.is_file():
        raise VideoError(f"File not found: {path}")
    if path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        raise VideoError(
            f"Unsupported format '{path.suffix}'. Supported: "
            f"{sorted(config.SUPPORTED_EXTENSIONS)}"
        )
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError(f"OpenCV cannot open this video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if not fps or math.isnan(fps) or fps <= 0:
            raise VideoError("Video reports an invalid FPS; cannot compute timestamps.")
        if frame_count <= 0 or width <= 0 or height <= 0:
            raise VideoError("Video reports no frames or an invalid frame size.")
        ok, _ = cap.read()
        if not ok:
            raise VideoError("Video opened but the first frame could not be decoded.")
    finally:
        cap.release()
    return VideoInfo(
        video_id=video_id,
        source_path=str(path),
        sha=fingerprint(path),
        duration_s=frame_count / fps,
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
    )


def _atomic_write_json(path: Path, payload) -> None:
    """Write via a temp file so an interrupted run never leaves half a JSON file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_records(video_dir: Path) -> list[FrameRecord]:
    meta = video_dir / "metadata.json"
    if not meta.exists():
        raise VideoError(f"No metadata at {meta}. Run extraction first.")
    return [FrameRecord(**r) for r in json.loads(meta.read_text(encoding="utf-8"))]


def frame_abspath(video_dir: Path, rec: FrameRecord) -> Path:
    return video_dir / rec.frame_path


def extract_frames(
    info: VideoInfo,
    video_dir: Path,
    interval_s: float = 1.0,
    force: bool = False,
    progress: Progress | None = None,
) -> tuple[list[FrameRecord], int]:
    """Save one frame per `interval_s` seconds. Returns (records, n_unreadable).

    Design notes
    - Frames are read sequentially (grab) and decoded only when needed. Seeking in
      H.264 is unreliable and slow; sequential reading gives exact timestamps.
    - A frame's timestamp is frame_number / fps (deterministic, no float drift).
    - Filenames encode the timestamp in ms, so extracting at a different interval
      adds files but never deletes earlier ones (originals/frames are preserved).
    - metadata.json is written last and atomically: if extraction is interrupted
      there is no metadata, so the next run knows it must redo the work.
    """
    if interval_s <= 0:
        raise ValueError("interval_s must be > 0")
    frames_dir = video_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    meta_path = video_dir / "metadata.json"
    info_path = video_dir / "info.json"

    if not force and meta_path.exists() and info_path.exists():
        try:
            prev = json.loads(info_path.read_text(encoding="utf-8"))
            records = load_records(video_dir)
            if (
                prev.get("sha") == info.sha
                and prev.get("interval_s") == interval_s
                and all(frame_abspath(video_dir, r).exists() for r in records)
            ):
                return records, int(prev.get("n_unreadable", 0))
        except Exception:
            pass  # fall through and re-extract

    meta_path.unlink(missing_ok=True)  # mark "in progress"

    cap = cv2.VideoCapture(info.source_path)
    if not cap.isOpened():
        raise VideoError(f"Cannot open {info.source_path}")
    records: list[FrameRecord] = []
    unreadable = 0
    frame_no = 0
    next_t = 0.0
    eps = 1e-6
    total_expected = int(info.duration_s // interval_s) + 1
    try:
        while cap.grab():
            ts = frame_no / info.fps
            if ts + eps >= next_t:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    name = f"frame_{int(round(ts * 1000)):08d}.jpg"
                    out = frames_dir / name
                    if not out.exists() or out.stat().st_size == 0:
                        cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    records.append(
                        FrameRecord(
                            video_id=info.video_id,
                            index=len(records),
                            filename=name,
                            frame_path=f"frames/{name}",
                            timestamp=round(ts, 3),
                        )
                    )
                    if progress:
                        progress("extract", len(records), total_expected)
                else:
                    unreadable += 1
                next_t += interval_s
                while next_t <= ts + eps:  # never fall behind after a gap
                    next_t += interval_s
            frame_no += 1
    finally:
        cap.release()

    if not records:
        raise VideoError("No frames could be extracted from this video.")
    _atomic_write_json(meta_path, [r.model_dump() for r in records])
    _atomic_write_json(
        info_path,
        {**info.model_dump(), "interval_s": interval_s, "n_unreadable": unreadable},
    )
    return records, unreadable
