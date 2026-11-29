"""The one reusable pipeline: validate -> extract -> select -> OCR -> embed -> index.

Every stage caches its output under data/processed/<video_id>/, so:
  * re-running on an unchanged video is instant (state.json says "complete"),
  * an interrupted run resumes (OCR / embedding caches are checkpointed),
  * original videos and extracted frames are never deleted.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable

from framepulse import config
from framepulse.filtering import select_frames
from framepulse.models import ProcessSummary
from framepulse.video import (
    VideoError,
    extract_frames,
    make_video_id,
    probe_video,
)

Progress = Callable[[str, int, int], None]


def _write_json(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_state(video_dir: Path) -> dict | None:
    p = video_dir / "state.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def list_videos(data_dir: Path | None = None) -> list[dict]:
    """All processed videos with their state (used by the CLI and the UI)."""
    out = []
    root = config.processed_dir(data_dir)
    if not root.exists():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        state = read_state(d)
        info_p = d / "info.json"
        info = json.loads(info_p.read_text(encoding="utf-8")) if info_p.exists() else {}
        out.append({"video_id": d.name, "state": state, "info": info})
    return out


def _preserve_original(video_path: Path, data_dir: Path | None) -> Path:
    """Copy the video into data/raw/ (if it isn't already there). Never moves/deletes."""
    raw = config.raw_dir(data_dir)
    raw.mkdir(parents=True, exist_ok=True)
    try:
        if video_path.resolve().parent == raw.resolve():
            return video_path
    except OSError:
        pass
    target = raw / video_path.name
    if not target.exists():
        shutil.copy2(video_path, target)
    return target


def process_video(
    video_path: str | Path,
    interval_s: float = 1.0,
    strategy: str = "all",
    strategy_params: dict | None = None,
    force: bool = False,
    data_dir: Path | None = None,
    progress: Progress | None = None,
    embedder=None,
) -> ProcessSummary:
    if strategy == "text_change":
        raise ValueError(
            "'text_change' needs OCR on every frame, so it can't be used to save "
            "compute. It is available in `evaluate` only."
        )
    video_path = Path(video_path)
    t0 = time.perf_counter()
    probe_video(video_path)  # fail fast with a clear message
    video_path = _preserve_original(video_path, data_dir)
    video_id = make_video_id(video_path, data_dir)
    vdir = config.video_dir(video_id, data_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    info = probe_video(video_path, video_id)

    wanted = {"interval_s": interval_s, "strategy": strategy,
              "strategy_params": {k: v for k, v in (strategy_params or {}).items()}}
    state = read_state(vdir)
    if (
        not force and state and state.get("status") == "complete"
        and state.get("sha") == info.sha
        and all(state.get(k) == v for k, v in wanted.items())
    ):
        s = ProcessSummary(**{**state["summary"], "cached": True})
        return s

    timings: dict[str, float] = {}
    _write_json(vdir / "state.json", {"status": "in_progress", "sha": info.sha, **wanted})

    # 1. extract
    t = time.perf_counter()
    records, unreadable = extract_frames(info, vdir, interval_s, force=force, progress=progress)
    timings["extract"] = round(time.perf_counter() - t, 2)

    # 2. select (decide which frames deserve OCR + embedding)
    t = time.perf_counter()
    result = select_frames(records, vdir, strategy, strategy_params)
    _write_json(vdir / "selection.json", result.to_dict())
    timings["select"] = round(time.perf_counter() - t, 2)
    selected = [records[i] for i in result.kept_indices]

    # 3. OCR (lazy imports: extraction/filtering work without the heavy ML stack)
    from framepulse.ocr import run_ocr

    t = time.perf_counter()
    ocr = run_ocr(selected, vdir, progress)
    timings["ocr"] = round(time.perf_counter() - t, 2)

    # 4. embeddings
    from framepulse.embeddings import run_embeddings

    t = time.perf_counter()
    vectors = run_embeddings(selected, vdir, embedder, progress)
    timings["embed"] = round(time.perf_counter() - t, 2)

    # 5. index
    from framepulse.index import index_frames

    t = time.perf_counter()
    index_frames(video_id, selected, vectors, ocr, data_dir)
    timings["index"] = round(time.perf_counter() - t, 2)
    timings["total"] = round(time.perf_counter() - t0, 2)

    summary = ProcessSummary(
        video_id=video_id,
        status="complete",
        interval_s=interval_s,
        strategy=strategy,
        strategy_params=wanted["strategy_params"],
        n_extracted=len(records),
        n_selected=len(selected),
        reduction_pct=round(result.reduction_pct, 2),
        n_unreadable=unreadable + result.n_unreadable,
        timings_s=timings,
    )
    _write_json(
        vdir / "state.json",
        {"status": "complete", "sha": info.sha, **wanted, "summary": summary.model_dump()},
    )
    return summary
