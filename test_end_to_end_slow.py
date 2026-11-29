"""Needs EasyOCR + OpenCLIP (downloads model weights on first run).
Run with:  python -m pytest -m slow
"""
import pytest

pytest.importorskip("easyocr")
pytest.importorskip("open_clip")
pytest.importorskip("chromadb")

from framepulse.evaluate import evaluate  # noqa: E402
from framepulse.pipeline import process_video  # noqa: E402
from framepulse.search import search  # noqa: E402

pytestmark = pytest.mark.slow


def test_process_search_evaluate(demo_video, data_dir):
    path, truth = demo_video
    s = process_video(path, interval_s=2.0, strategy="all", data_dir=data_dir)
    assert s.n_selected == s.n_extracted > 0
    again = process_video(path, interval_s=2.0, strategy="all", data_dir=data_dir)
    assert again.cached

    # alpha=0: OCR keywords only, so this assertion does not depend on CLIP weights
    res = search("sql join query", video_id="demo", top_k=3, alpha=0.0, data_dir=data_dir)
    assert res and 32 <= res[0].timestamp <= 48  # the JOIN slide in the demo video

    qfile = data_dir / "q.json"
    import json
    qfile.write_text(json.dumps({**truth, "video_id": s.video_id}))
    out = evaluate(qfile, top_k=3, data_dir=data_dir)
    assert {r["config"].split("(")[0] for r in out["rows"]} >= {"all", "ssim_global", "ssim_tiled"}
