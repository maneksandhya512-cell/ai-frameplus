"""Synthetic lecture video with KNOWN content, for smoke tests and a first evaluation.

Why: you can verify the whole pipeline in minutes without hunting for a video, and
the ground truth (what is on screen when) is known exactly. The slides deliberately
include the hard case for SSIM: content that GROWS one line at a time (code, a
worked solution), where each step changes only a small part of the picture.

This is a toy: clean rendered text is far easier for OCR than a real lecture. Real
accuracy must be measured on your own videos.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 540
BG = (250, 250, 250)
INK = (30, 30, 30)

# (title, [lines revealed one by one], seconds per line, hold seconds at end)
SLIDES = [
    ("Binary Search Algorithm", ["Divide and conquer on a sorted array"], 4, 4),
    ("Binary search code", [
        "def binary_search(arr, target):",
        "    low, high = 0, len(arr) - 1",
        "    while low <= high:",
        "        mid = (low + high) // 2",
        "        if arr[mid] == target: return mid",
    ], 4, 4),
    ("SQL JOIN query", [
        "SELECT orders.id, customers.name",
        "FROM orders",
        "JOIN customers ON orders.customer_id = customers.id",
        "WHERE orders.total > 100;",
    ], 4, 4),
    ("Integration by parts example", [
        "Integrate x * e^x dx",
        "Let u = x and dv = e^x dx",
        "Then du = dx and v = e^x",
        "uv - integral v du = x e^x - integral e^x dx",
        "Answer: x e^x - e^x + C",
    ], 4, 4),
    ("Database normalization", [
        "1NF: atomic values only",
        "2NF: remove partial dependencies",
        "3NF: remove transitive dependencies",
    ], 4, 4),
]

# query -> (slide title that answers it)
QUERIES = [
    ("Find the slide explaining binary search", "Binary Search Algorithm"),
    ("python binary search code with while loop", "Binary search code"),
    ("Show me where a SQL JOIN query is written", "SQL JOIN query"),
    ("Find the integration by parts worked example", "Integration by parts example"),
    ("database normalization 1NF 2NF 3NF", "Database normalization"),
]


def _draw(title: str, lines: list[str]) -> np.ndarray:
    img = np.full((H, W, 3), BG, dtype=np.uint8)
    cv2.putText(img, title, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (150, 40, 40), 3, cv2.LINE_AA)
    cv2.line(img, (40, 90), (W - 40, 90), (150, 40, 40), 2)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (50, 160 + i * 58), cv2.FONT_HERSHEY_SIMPLEX, 0.95, INK, 2, cv2.LINE_AA)
    return img


def make_demo_video(out_path: str | Path, fps: int = 10) -> dict:
    """Write the video and a matching ground-truth queries file. Returns the truth dict."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open a video writer (mp4v codec missing?)")
    t, spans = 0.0, {}
    for title, lines, per_line, hold in SLIDES:
        start = t
        for k in range(1, len(lines) + 1):
            dur = per_line + (hold if k == len(lines) else 0)
            frame = _draw(title, lines[:k])
            for _ in range(int(dur * fps)):
                writer.write(frame)
            t += dur
        spans[title] = [round(start, 2), round(t, 2)]
    writer.release()

    truth = {
        "video_id": out_path.stem,
        "queries": [
            {"query": q, "relevant": [spans[title]]} for q, title in QUERIES
        ],
    }
    truth_path = out_path.with_suffix(".queries.json")
    truth_path.write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return truth
