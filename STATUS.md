# FramePulse AI - Status (2026-10-27)

## What exists
Full prototype: extraction, 5 selection strategies, OCR, CLIP embeddings, ChromaDB index,
hybrid search, Streamlit UI, CLI, automated evaluation, 19 tests.

## What was verified, and where
Built and tested in a Linux cloud sandbox, NOT on your Windows machine and NOT on `lecture.mp4`.

| Item | Result |
|---|---|
| Extraction: timestamps, counts, caching, interrupted run leaves no metadata | Tested (pytest) on a synthetic video |
| Filters: fixed, ssim_global, ssim_tiled, text_change, decision logs, max_gap bound | Tested (pytest) |
| EasyOCR on rendered slide text | Worked on the synthetic video (clean text; real lectures will be harder) |
| Index -> search -> evaluate plumbing, re-run caching | Worked end to end |
| OCR-keyword retrieval (alpha=0) | Correct slide ranked first for the demo queries |
| Streamlit app | Loads and runs a search with no exceptions (headless test, not viewed in a browser) |
| **CLIP with real pretrained weights** | **NOT verified.** The sandbox could not download them. The code path ran with random weights, so CLIP-based ranking (alpha > 0) is unproven. |
| Windows 11 behaviour | Not tested |
| Real lecture video, handwriting, math OCR quality | Not tested |

## What the synthetic experiment showed (toy data, treat as illustration only)
92-second generated lecture, 5 slides where content grows one line at a time:
- `ssim_global` (threshold 0.5): kept 1 frame, search quality collapsed. This reproduces
  your first lecture failure (2 of 272 frames).
- `ssim_tiled`: kept 15 of 46 frames, all queries still answered, but 4.4% of distinct
  words were lost, so it still misses some small changes.
- `text_change`: kept 16 of 46, no word loss, but needs OCR on every frame.
- `fixed` every 3 s: 50% reduction with no loss here, a strong baseline that any
  fancier filter must beat on your real videos.

These numbers come from clean synthetic slides and 5 queries. Do not quote them as results.

## Known limitations
- Thresholds are untuned starting points. Tune with `evaluate` on labelled real queries.
- OCR is exact-token BM25: OCR typos reduce keyword matches (no fuzzy matching yet).
- CLIP text is limited to 77 tokens and is weak at reading equations/code.
- Handwriting and math notation will OCR poorly with EasyOCR.
- P@K naturally drops when a filter keeps fewer frames (fewer relevant frames exist);
  read it together with R@K, Success@K and MRR.
- Old scripts' `metadata.json` files use a different path format; re-run `process`
  on your videos (it is fast) instead of reusing them.

## Next steps
1. Install, run the quick start, run `python -m pytest -m slow` on your machine with real weights.
2. Process `lecture.mp4` with `--strategy all`, then write 15-20 labelled queries.
3. Run `evaluate`, pick a filter by evidence, document the trade-off.
4. Optional: fuzzy OCR matching, a vision-language descriptions stage, SQLite metadata.
