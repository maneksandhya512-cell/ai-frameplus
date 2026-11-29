"""Automated evaluation (Phase 7): retrieval quality vs. frame reduction.

How it works (no manual frame inspection):
  1. Process the video once with strategy "all" (every extracted frame is OCR'd,
     embedded and indexed).
  2. For each candidate filtering strategy, compute which frames it WOULD keep.
  3. Run every labelled query, but restrict results to the kept frames. This is
     exactly what search would return had we indexed only those frames, without
     re-running OCR/CLIP for each strategy.
  4. Report reduction, retrieval metrics, and label-free text-preservation proxies.

Ground truth file (JSON):
  {"video_id": "lecture",
   "queries": [{"query": "...", "relevant": [[start_s, end_s], ...]}, ...]}
A result is a hit when its timestamp is inside a relevant interval (+/- tolerance).

Metrics (K = top_k)
  P@K        hits among the K slots / K  (a short result list is penalised)
  R@K        relevant INTERVALS covered by at least one hit in the top K
  Success@K  1 if any hit in the top K
  MRR        mean of 1/rank of the first hit
Never present these as general claims: they hold for YOUR videos and YOUR queries.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from framepulse import config
from framepulse.filtering import DEFAULT_PARAMS, select_frames, text_preservation
from framepulse.ocr import load_ocr_cache
from framepulse.search import search
from framepulse.video import load_records

DEFAULT_CONFIGS: list[tuple[str, dict]] = [
    ("all", {}),
    ("fixed", {"every_s": 3.0}),
    ("fixed", {"every_s": 10.0}),
    ("ssim_global", {"threshold": 0.50, "min_gap": 3.0}),
    ("ssim_tiled", {"threshold": 0.85, "min_gap": 2.0, "max_gap": 10.0}),
    ("text_change", {"threshold": 0.80, "min_gap": 1.0, "max_gap": 10.0}),
]


def _in_any(ts: float, intervals: list[list[float]], tol: float) -> int | None:
    for k, (a, b) in enumerate(intervals):
        if a - tol <= ts <= b + tol:
            return k
    return None


def _label(strategy: str, params: dict) -> str:
    merged = {**DEFAULT_PARAMS[strategy], **params}
    bits = ",".join(f"{k}={v}" for k, v in merged.items() if v is not None)
    return f"{strategy}({bits})" if bits else strategy


def evaluate(
    queries_file: str | Path,
    top_k: int = 5,
    alphas: tuple[float, ...] = (0.0, 0.5, 1.0),
    tolerance_s: float = 1.0,
    configs: list[tuple[str, dict]] | None = None,
    data_dir: Path | None = None,
    embedder=None,
) -> dict:
    truth = json.loads(Path(queries_file).read_text(encoding="utf-8"))
    video_id = truth["video_id"]
    vdir = config.video_dir(video_id, data_dir)
    records = load_records(vdir)
    ocr_cache = load_ocr_cache(vdir)
    if any(r.filename not in ocr_cache for r in records):
        raise RuntimeError(
            f"'{video_id}' is not fully OCR'd. Run:  process <video> --strategy all  first."
        )
    texts = {fn: v.get("text", "") for fn, v in ocr_cache.items()}

    rows = []
    for strategy, params in (configs or DEFAULT_CONFIGS):
        sel = select_frames(records, vdir, strategy, params, ocr_texts=texts)
        allowed = set(sel.kept_indices)
        pres = text_preservation(records, sel.kept_indices, texts)
        for alpha in alphas:
            p_sum = r_sum = s_sum = mrr_sum = 0.0
            latencies = []
            for q in truth["queries"]:
                t0 = time.perf_counter()
                res = search(q["query"], video_id=video_id, top_k=top_k, alpha=alpha,
                             allowed_indices=allowed, data_dir=data_dir, embedder=embedder)
                latencies.append(time.perf_counter() - t0)
                intervals = q["relevant"]
                hits, covered, first = 0, set(), None
                for rank, r in enumerate(res, 1):
                    k = _in_any(r.timestamp, intervals, tolerance_s)
                    if k is not None:
                        hits += 1
                        covered.add(k)
                        first = first or rank
                p_sum += hits / top_k
                r_sum += len(covered) / len(intervals)
                s_sum += 1.0 if hits else 0.0
                mrr_sum += 1.0 / first if first else 0.0
            n = len(truth["queries"])
            rows.append({
                "config": _label(strategy, params),
                "alpha": alpha,
                "frames_kept": sel.n_kept,
                "frames_total": sel.n_total,
                "reduction_pct": round(sel.reduction_pct, 2),
                f"P@{top_k}": round(p_sum / n, 3),
                f"R@{top_k}": round(r_sum / n, 3),
                f"Success@{top_k}": round(s_sum / n, 3),
                "MRR": round(mrr_sum / n, 3),
                "latency_ms": round(1000 * sum(latencies) / len(latencies), 1),
                **pres,
            })
    out = {"video_id": video_id, "n_queries": len(truth["queries"]), "top_k": top_k,
           "tolerance_s": tolerance_s, "rows": rows}
    eval_dir = config.get_data_dir() / "eval" if data_dir is None else data_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / f"eval_{video_id}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (eval_dir / f"eval_{video_id}.md").write_text(to_markdown(out), encoding="utf-8")
    return out


def to_markdown(result: dict) -> str:
    k = result["top_k"]
    cols = ["config", "alpha", "frames_kept", "reduction_pct", f"P@{k}", f"R@{k}",
            f"Success@{k}", "MRR", "token_coverage", "stale_frame_pct", "latency_ms"]
    head = f"# Evaluation: {result['video_id']}  ({result['n_queries']} queries, top_k={k})\n\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in result["rows"]:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    note = (
        "\n\nalpha: 1.0 = CLIP only, 0.0 = OCR keywords only, 0.5 = blend.\n"
        "token_coverage / stale_frame_pct are OCR-based proxies, not ground truth.\n"
    )
    return head + "\n".join(lines) + note
