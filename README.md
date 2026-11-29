# FramePulse AI

Search technical videos (lectures, tutorials, slides) by what is shown on screen.
Upload a video, search in plain English, get ranked frames with timestamps.

Pipeline: **validate -> extract frames (OpenCV) -> select frames (SSIM / fixed / text-change) -> OCR (EasyOCR) -> CLIP embeddings (OpenCLIP) -> ChromaDB -> hybrid search -> Streamlit UI**.

> Portfolio project. Existing tools already do AI video search; the contribution here is a
> measured study of **how much frame filtering you can do before technical-lecture search
> quality drops**. See `STATUS.md` for what has and has not been verified.

## Setup (Windows PowerShell, from the project root)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
The first OCR/CLIP run downloads model weights (a few hundred MB) once.

## Quick start

```powershell
# 1. Smoke test with a synthetic lecture that has known content
$env: PYTHONPATH = "src" #powershell: run once per terminal window
python -m framepulse make-demo-video
python -m framepulse process data\raw\demo.mp4
python -m framepulse search "sql join query" --video demo
python -m framepulse evaluate data\raw\demo.queries.json

# 2. Your own video
python -m framepulse process data\raw\lecture.mp4 --interval 1
python -m framepulse search "integration by parts worked example" --video lecture

# 3. UI
streamlit run app.py
```

Run the tests: `python -m pytest -m "not slow"` (fast, no model downloads) and
`python -m pytest -m slow` (full pipeline with OCR + CLIP).

## Commands

| Command | Purpose |
|---|---|
| `process VIDEO [--interval S] [--strategy all\|fixed\|ssim_global\|ssim_tiled] [--force]` | Whole pipeline; cached per video |
| `preview-filter VIDEO_ID --strategy ...` | See what a filter keeps and *why*, no OCR/CLIP needed |
| `search "query" [--video ID] [-k 5] [--alpha 0.5]` | Ranked timestamps |
| `evaluate QUERIES.json` | Compare strategies: reduction vs Precision/Recall/MRR |
| `list` | Processed videos |
| `make-demo-video` | Synthetic lecture + ground-truth queries |

## Layout

```
app.py                      Streamlit UI
src/framepulse/
  config.py                 all paths in one place (override with FRAMEPULSE_DATA)
  models.py                 Pydantic data contracts
  video.py                  validation + frame extraction
  filtering.py              all/fixed/ssim_global/ssim_tiled/text_change + decision logs
  ocr.py  embeddings.py     EasyOCR and OpenCLIP, with resumable caches
  index.py  search.py       ChromaDB storage; CLIP + BM25 hybrid ranking
  pipeline.py               the one reusable pipeline + state/skip logic
  evaluate.py               automated evaluation
  demo.py  cli.py  text.py
tests/                      pytest suite
data/                       raw videos, processed/<video_id>/, chroma/, eval/  (git-ignored)
```

## Design decisions worth being able to explain

1. **One pipeline, per-video folders.** No per-video scripts; `processed/<video_id>/` keeps
   frames, metadata, OCR/embedding caches and `state.json`.
2. **Caches + atomic writes = resumable.** Interrupted runs resume; unchanged videos are skipped.
3. **Sequential frame reading, timestamp = frame_no / fps.** Seeking in H.264 is unreliable.
4. **Tiled SSIM.** Whole-image SSIM barely changes when one line is added to a slide, so
   the *worst tile* decides instead.
5. **Safeguards are logged, not hidden.** `max_gap` keeps are labelled `max_gap`, so you can
   see if a "filter" is really just fixed sampling.
6. **Hybrid search.** CLIP is weak at exact words (code, equations); OCR + BM25 covers them.
7. **Evaluation without re-processing.** Index everything once, then simulate each filter by
   restricting results to its kept frames.

## Evaluation file format

```json
{"video_id": "lecture",
 "queries": [{"query": "integration by parts example", "relevant": [[120, 180]]}]}
```

`relevant` is a list of `[start_s, end_s]` intervals where the answer is on screen.
Write 15-20 of these for each real video. That is the labelling work only you can do.
