"""OCR with EasyOCR, cached per video so interrupted runs resume (Feature 4)."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2

from framepulse.models import FrameRecord

Progress = Callable[[str, int, int], None]
MAX_WIDTH = 1280      # downscale huge frames: big speed-up, text stays legible
MIN_CONFIDENCE = 0.30  # drop low-confidence detections (usually noise)


@lru_cache(maxsize=1)
def get_reader():
    """Load the EasyOCR model once (first call downloads weights, ~100 MB)."""
    import easyocr

    try:
        import torch

        gpu = torch.cuda.is_available()
    except Exception:
        gpu = False
    return easyocr.Reader(["en"], gpu=gpu, verbose=False)


def ocr_image(path: Path) -> dict:
    img = cv2.imread(str(path))
    if img is None:
        return {"text": "", "conf": 0.0, "ok": False}
    h, w = img.shape[:2]
    if w > MAX_WIDTH:
        img = cv2.resize(img, (MAX_WIDTH, int(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
    results = get_reader().readtext(img, detail=1, paragraph=False)
    kept = [(t, c) for _, t, c in results if c >= MIN_CONFIDENCE and t.strip()]
    text = " ".join(t.strip() for t, _ in kept)
    conf = sum(c for _, c in kept) / len(kept) if kept else 0.0
    return {"text": text, "conf": round(float(conf), 3), "ok": True}


def load_ocr_cache(video_dir: Path) -> dict[str, dict]:
    path = video_dir / "ocr.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}  # corrupted cache: recompute rather than crash


def _save(video_dir: Path, cache: dict) -> None:
    path = video_dir / "ocr.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache), encoding="utf-8")
    os.replace(tmp, path)


def run_ocr(
    records: list[FrameRecord],
    video_dir: Path,
    progress: Progress | None = None,
    save_every: int = 20,
) -> dict[str, dict]:
    """OCR every record not already in the cache; returns filename -> {text, conf}."""
        # Ignore earlier failures so they are retried instead of reused as empty text.
    cache = {k: v for k, v in load_ocr_cache(video_dir).items() if v.get("ok")}
    todo = [r for r in records if r.filename not in cache]
    if todo:
        get_reader()  # fails loudly now (e.g. no internet for the first model download)
    for n, rec in enumerate(todo, 1):
        try:
            cache[rec.filename] = ocr_image(video_dir / rec.frame_path)
        except Exception as exc:  # one bad frame must not kill the whole run
            cache[rec.filename] = {"text": "", "conf": 0.0, "ok": False, "error": str(exc)}
        if progress:
            progress("ocr", n, len(todo))
        if n % save_every == 0:
            _save(video_dir, cache)
    if todo:
        _save(video_dir, cache)
    return {r.filename: cache[r.filename] for r in records}
