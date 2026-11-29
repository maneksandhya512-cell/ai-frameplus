"""Frame selection strategies (Feature 3).

Every strategy answers one question: "which extracted frames do we keep?"
They all return the same FilterResult, including a per-frame decision log with a
*reason*, so you can see WHY a frame was kept (e.g. 'changed' vs 'max_gap').

Strategies
- all          keep every extracted frame (baseline)
- fixed        keep one frame every `every_s` seconds (baseline, no image analysis)
- ssim_global  keep when whole-image SSIM against the last KEPT frame < threshold
- ssim_tiled   same, but SSIM is computed per tile and the WORST tile decides.
               A new line of code or equation changes only a few tiles; whole-image
               SSIM barely moves, tile-level SSIM notices it.
- text_change  keep when OCR text changed (token Jaccard < threshold). Needs OCR
               on every frame, so it is for evaluation, not for saving compute.

Safeguards (apply to ssim_* and text_change)
- min_gap  don't even compare frames closer than this many seconds to the last kept
- max_gap  force a keep if nothing was kept for this long (bounds how much can be
           missed). Frames kept this way are labelled 'max_gap' in the log, so a
           result that is "just fixed sampling in disguise" is visible.

Semantics match your existing scripts: a LOWER similarity score means MORE change,
and a frame is kept when score < threshold. A HIGHER threshold keeps MORE frames.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from framepulse.models import FrameRecord
from framepulse.text import content_tokens, jaccard

EPS = 1e-6
STRATEGIES = ("all", "fixed", "ssim_global", "ssim_tiled", "text_change")

# Starting points only. They are NOT tuned; use `evaluate` to compare them.
DEFAULT_PARAMS: dict[str, dict] = {
    "all": {},
    "fixed": {"every_s": 3.0},
    "ssim_global": {"threshold": 0.50, "min_gap": 3.0, "max_gap": None},
    "ssim_tiled": {"threshold": 0.85, "min_gap": 2.0, "max_gap": 10.0, "grid": (4, 4)},
    "text_change": {"threshold": 0.80, "min_gap": 1.0, "max_gap": 10.0},
}


@dataclass
class Decision:
    index: int
    timestamp: float
    kept: bool
    reason: str  # first | changed | max_gap | fixed | all | similar | min_gap | unreadable
    score: float | None = None


@dataclass
class FilterResult:
    strategy: str
    params: dict
    n_total: int
    kept_indices: list[int]
    decisions: list[Decision] = field(default_factory=list)

    @property
    def n_kept(self) -> int:
        return len(self.kept_indices)

    @property
    def reduction_pct(self) -> float:
        return 0.0 if not self.n_total else 100.0 * (1 - self.n_kept / self.n_total)

    @property
    def n_unreadable(self) -> int:
        return sum(1 for d in self.decisions if d.reason == "unreadable")

    @property
    def reason_counts(self) -> dict[str, int]:
        return dict(Counter(d.reason for d in self.decisions))

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.params.items()},
            "n_total": self.n_total,
            "n_kept": self.n_kept,
            "reduction_pct": round(self.reduction_pct, 2),
            "reason_counts": self.reason_counts,
            "kept_indices": self.kept_indices,
            "decisions": [asdict(d) for d in self.decisions],
        }


# ---------------------------------------------------------------- image metrics
def load_small_gray(path: Path, size: tuple[int, int] = (512, 288)) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def ssim_global(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(a, b, data_range=255))


def ssim_tiled_min(a: np.ndarray, b: np.ndarray, grid: tuple[int, int] = (4, 4)) -> float:
    """Mean SSIM inside each grid tile; return the lowest tile (= biggest change)."""
    _, ssim_map = structural_similarity(a, b, data_range=255, full=True)
    rows, cols = grid
    h, w = ssim_map.shape
    worst = 1.0
    for r in range(rows):
        for c in range(cols):
            tile = ssim_map[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols]
            worst = min(worst, float(tile.mean()))
    return worst


# ---------------------------------------------------------------- the strategies
def _finish(strategy, params, n_total, decisions) -> FilterResult:
    kept = [d.index for d in decisions if d.kept]
    return FilterResult(strategy, params, n_total, kept, decisions)


def _select_all(records, params) -> FilterResult:
    ds = [Decision(r.index, r.timestamp, True, "all") for r in records]
    return _finish("all", params, len(records), ds)


def _select_fixed(records, params) -> FilterResult:
    every = float(params["every_s"])
    ds, last_ts = [], None
    for r in records:
        if last_ts is None or r.timestamp - last_ts >= every - EPS:
            ds.append(Decision(r.index, r.timestamp, True, "first" if last_ts is None else "fixed"))
            last_ts = r.timestamp
        else:
            ds.append(Decision(r.index, r.timestamp, False, "min_gap"))
    return _finish("fixed", params, len(records), ds)


def _select_by_change(strategy, records, params, score_fn, changed) -> FilterResult:
    """Shared loop: compare each candidate with the last KEPT frame.

    score_fn(last_item, item) -> similarity;  `changed(score)` -> bool.
    Items are whatever the caller prepared per record (image array or token set);
    None means "unreadable".
    """
    min_gap = float(params.get("min_gap") or 0.0)
    max_gap = params.get("max_gap")
    ds: list[Decision] = []
    last_item, last_ts = None, None
    for r, item in records:
        if item is None:
            ds.append(Decision(r.index, r.timestamp, False, "unreadable"))
            continue
        if last_item is None:
            ds.append(Decision(r.index, r.timestamp, True, "first"))
            last_item, last_ts = item, r.timestamp
            continue
        dt = r.timestamp - last_ts
        if dt < min_gap - EPS:
            ds.append(Decision(r.index, r.timestamp, False, "min_gap"))
            continue
        score = score_fn(last_item, item)
        if changed(score):
            ds.append(Decision(r.index, r.timestamp, True, "changed", round(score, 4)))
        elif max_gap is not None and dt >= float(max_gap) - EPS:
            ds.append(Decision(r.index, r.timestamp, True, "max_gap", round(score, 4)))
        else:
            ds.append(Decision(r.index, r.timestamp, False, "similar", round(score, 4)))
        if ds[-1].kept:
            last_item, last_ts = item, r.timestamp
    return _finish(strategy, params, len(records), ds)


def select_frames(
    records: list[FrameRecord],
    video_dir: Path,
    strategy: str = "all",
    params: dict | None = None,
    ocr_texts: dict[str, str] | None = None,
) -> FilterResult:
    """Run one strategy. `params` overrides DEFAULT_PARAMS for that strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {STRATEGIES}")
    merged = {**DEFAULT_PARAMS[strategy], **(params or {})}
    if strategy == "all":
        return _select_all(records, merged)
    if strategy == "fixed":
        return _select_fixed(records, merged)

    if strategy in ("ssim_global", "ssim_tiled"):
        items = [(r, load_small_gray(video_dir / r.frame_path)) for r in records]
        thr = float(merged["threshold"])
        if strategy == "ssim_global":
            fn = ssim_global
        else:
            grid = tuple(merged.get("grid", (4, 4)))
            fn = lambda a, b: ssim_tiled_min(a, b, grid)  # noqa: E731
        return _select_by_change(strategy, items, merged, fn, lambda s: s < thr)

    # text_change
    if ocr_texts is None:
        raise ValueError("text_change needs OCR text for every frame (ocr_texts).")
    thr = float(merged["threshold"])
    items = [(r, set(content_tokens(ocr_texts.get(r.filename, "")))) for r in records]
    return _select_by_change(strategy, items, merged, jaccard, lambda s: s < thr)


# ---------------------------------------------------------------- label-free quality
def text_preservation(
    records: list[FrameRecord], kept_indices: list[int], ocr_texts: dict[str, str]
) -> dict[str, float]:
    """Label-free proxies for 'did filtering lose information?' using OCR text.

    token_coverage  share of distinct words in the full video that survive in kept frames
    stale_frame_pct share of ALL frames whose nearest earlier kept frame shows noticeably
                    different text (Jaccard < 0.7). These are moments a searcher would
                    land on a stale frame.
    Both depend on OCR quality, so treat them as indicators, not ground truth.
    """
    if not records or not kept_indices:
        return {"token_coverage": 0.0, "stale_frame_pct": 100.0}
    toks = {r.index: set(content_tokens(ocr_texts.get(r.filename, ""))) for r in records}
    all_tokens = set().union(*toks.values())
    kept_set = set(kept_indices)
    kept_tokens = set().union(*(toks[i] for i in kept_indices))
    coverage = 1.0 if not all_tokens else len(kept_tokens & all_tokens) / len(all_tokens)
    stale, last_kept = 0, None
    for r in records:
        if r.index in kept_set:
            last_kept = r.index
        if last_kept is None:
            stale += 1
        elif jaccard(toks[r.index], toks[last_kept]) < 0.7:
            stale += 1
    return {
        "token_coverage": round(100 * coverage, 2),
        "stale_frame_pct": round(100 * stale / len(records), 2),
    }
