"""Streamlit UI: upload -> process -> search -> inspect.

Run from the project root:   streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from framepulse import config  # noqa: E402
from framepulse.filtering import DEFAULT_PARAMS  # noqa: E402
from framepulse.pipeline import list_videos, process_video  # noqa: E402
from framepulse.search import format_timestamp, search  # noqa: E402
from framepulse.video import VideoError  # noqa: E402

st.set_page_config(page_title="FramePulse AI", layout="wide")
st.title("FramePulse AI")
st.caption("Search technical videos by what is shown on screen.")


@st.cache_resource(show_spinner="Loading CLIP model (first time downloads weights)...")
def _embedder():
    from framepulse.embeddings import get_embedder

    return get_embedder()


def _show_image(path) -> None:
    """Newer Streamlit uses width='stretch'; older versions use use_container_width."""
    try:
        st.image(str(path), width="stretch")
    except TypeError:
        st.image(str(path), use_container_width=True)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("1. Add a video")
    upload = st.file_uploader("MP4 video", type=["mp4", "mov", "mkv", "avi", "webm"])
    interval = st.number_input("Seconds between frames", 0.5, 30.0, 1.0, 0.5)
    strategy = st.selectbox(
        "Frame selection", ["all", "fixed", "ssim_tiled", "ssim_global"],
        help="'all' is the safe baseline. The others reduce OCR/CLIP work but are "
             "NOT validated: run the evaluation before trusting them.")
    params = dict(DEFAULT_PARAMS[strategy])
    if strategy == "fixed":
        params["every_s"] = st.number_input("Keep one frame every (s)", 1.0, 60.0, 3.0)
    elif strategy in ("ssim_tiled", "ssim_global"):
        params["threshold"] = st.slider("SSIM threshold (higher keeps more)", 0.1, 0.99,
                                        float(params["threshold"]))
        params["min_gap"] = st.number_input("Min gap (s)", 0.0, 30.0, float(params["min_gap"]))
        mg = st.number_input("Max gap (s, 0 = none)", 0.0, 120.0, float(params.get("max_gap") or 0.0))
        params["max_gap"] = mg or None
        params.pop("grid", None)
    force = st.checkbox("Reprocess even if already done")

    if st.button("Process video", type="primary", disabled=upload is None):
        raw = config.raw_dir()
        raw.mkdir(parents=True, exist_ok=True)
        target = raw / upload.name
        if not target.exists():
            target.write_bytes(upload.getbuffer())  # keep the original
        bar, label = st.progress(0.0), st.empty()

        def on_progress(stage: str, done: int, total: int) -> None:
            bar.progress(min(done / max(total, 1), 1.0))
            label.text(f"{stage}: {done}/{total}")

        try:
            _embedder()
            summary = process_video(target, interval_s=interval, strategy=strategy,
                                    strategy_params={k: v for k, v in params.items() if k != "grid"},
                                    force=force, progress=on_progress, embedder=_embedder())
            st.success(f"{summary.video_id}: indexed {summary.n_selected}/{summary.n_extracted} "
                       f"frames ({summary.reduction_pct}% reduction) in "
                       f"{summary.timings_s.get('total')} s"
                       + (" (cached)" if summary.cached else ""))
        except VideoError as exc:
            st.error(f"Problem with this video: {exc}")
        except Exception as exc:  # show it, don't crash the page
            st.error(f"Processing failed: {exc}")

    st.divider()
    st.header("Processed videos")
    videos = list_videos()
    if not videos:
        st.write("None yet.")
    for v in videos:
        s = (v["state"] or {}).get("status", "unknown")
        st.write(f"**{v['video_id']}** - {s}")

# ------------------------------------------------------------------ search
st.header("2. Search")
done_ids = [v["video_id"] for v in list_videos() if (v["state"] or {}).get("status") == "complete"]
col_q, col_v, col_k = st.columns([4, 2, 1])
query = col_q.text_input("What are you looking for?",
                         placeholder="e.g. integration by parts worked example")
scope = col_v.selectbox("Video", ["All videos"] + done_ids)
top_k = col_k.number_input("Results", 1, 30, 6)
alpha = st.slider("Ranking: OCR keywords <-> CLIP visual match", 0.0, 1.0, 0.5, 0.1,
                  help="0 = only words read from the frame, 1 = only CLIP image-text match")

if query:
    if not done_ids:
        st.info("Process a video first (sidebar).")
    else:
        results = search(query, video_id=None if scope == "All videos" else scope,
                         top_k=int(top_k), alpha=alpha, embedder=_embedder())
        if not results:
            st.warning("No results.")
        cols = st.columns(3)
        for i, r in enumerate(results):
            with cols[i % 3]:
                _show_image(r.abs_path())
                st.markdown(f"**{format_timestamp(r.timestamp)}** - `{r.video_id}` "
                            f"- score {r.score:.2f}")
                st.caption(f"clip {r.clip_score:.3f} | text {r.text_score:.2f}")
                if r.text:
                    st.caption(r.text[:140] + ("..." if len(r.text) > 140 else ""))
                src = next((v["info"].get("source_path") for v in list_videos()
                            if v["video_id"] == r.video_id), None)
                if src and Path(src).exists() and st.button("Play from here", key=f"play{i}"):
                    st.video(src, start_time=int(r.timestamp))
