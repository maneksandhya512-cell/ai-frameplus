import pytest

from framepulse import config
from framepulse.filtering import select_frames, text_preservation
from framepulse.video import extract_frames, probe_video


@pytest.fixture()
def lecture(demo_video, data_dir):
    path, _ = demo_video
    info = probe_video(path, "demo")
    vdir = config.video_dir("demo", data_dir)
    recs, _ = extract_frames(info, vdir, 1.0)
    return recs, vdir


def test_all_keeps_everything(lecture):
    recs, vdir = lecture
    res = select_frames(recs, vdir, "all")
    assert res.n_kept == len(recs) and res.reduction_pct == 0


def test_fixed_spacing(lecture):
    recs, vdir = lecture
    res = select_frames(recs, vdir, "fixed", {"every_s": 5.0})
    kept_ts = [recs[i].timestamp for i in res.kept_indices]
    assert all(b - a >= 5.0 for a, b in zip(kept_ts, kept_ts[1:]))
    assert kept_ts[0] == 0.0


def test_decision_log_is_complete_and_explains_itself(lecture):
    recs, vdir = lecture
    res = select_frames(recs, vdir, "ssim_tiled")
    assert len(res.decisions) == len(recs)
    assert {d.reason for d in res.decisions} <= {
        "first", "changed", "max_gap", "similar", "min_gap", "unreadable"}
    assert res.decisions[0].reason == "first"


def test_tiled_ssim_keeps_more_than_global_on_growing_content(lecture):
    """The documented failure mode: appended lines barely move whole-image SSIM."""
    recs, vdir = lecture
    glob = select_frames(recs, vdir, "ssim_global", {"threshold": 0.5, "min_gap": 0})
    tiled = select_frames(recs, vdir, "ssim_tiled", {"threshold": 0.85, "min_gap": 0,
                                                     "max_gap": None})
    assert tiled.n_kept > glob.n_kept


def test_max_gap_bounds_the_silence(lecture):
    recs, vdir = lecture
    res = select_frames(recs, vdir, "ssim_global",
                        {"threshold": 0.01, "min_gap": 0, "max_gap": 8.0})
    kept_ts = [recs[i].timestamp for i in res.kept_indices]
    assert max(b - a for a, b in zip(kept_ts, kept_ts[1:])) <= 8.0 + 1e-6


def test_text_change_needs_ocr(lecture):
    recs, vdir = lecture
    with pytest.raises(ValueError):
        select_frames(recs, vdir, "text_change")


def test_text_change_and_preservation_metrics(lecture):
    recs, vdir = lecture
    texts = {r.filename: ("alpha beta" if r.timestamp < 20 else "gamma delta epsilon")
             for r in recs}
    res = select_frames(recs, vdir, "text_change", {"max_gap": None}, ocr_texts=texts)
    assert res.n_kept == 2  # first frame + the one frame where the text flips
    pres = text_preservation(recs, res.kept_indices, texts)
    assert pres["token_coverage"] == 100.0 and pres["stale_frame_pct"] == 0.0
    only_first = text_preservation(recs, [0], texts)
    assert only_first["token_coverage"] < 100.0 and only_first["stale_frame_pct"] > 0


def test_unknown_strategy_rejected(lecture):
    recs, vdir = lecture
    with pytest.raises(ValueError):
        select_frames(recs, vdir, "magic")
