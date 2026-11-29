import cv2
import pytest

from framepulse import config
from framepulse.video import VideoError, extract_frames, make_video_id, probe_video


def test_probe_reports_duration_fps_size(demo_video):
    path, _ = demo_video
    info = probe_video(path, "demo")
    assert info.fps == pytest.approx(10.0)
    assert info.duration_s == pytest.approx(92.0, abs=0.2)
    assert (info.width, info.height) == (960, 540)


def test_probe_rejects_bad_inputs(tmp_path):
    with pytest.raises(VideoError):
        probe_video(tmp_path / "missing.mp4")
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("x")
    with pytest.raises(VideoError):
        probe_video(bad_ext)
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"this is not a video")
    with pytest.raises(VideoError):
        probe_video(corrupt)


def test_extraction_timestamps_and_count(demo_video, data_dir):
    path, _ = demo_video
    info = probe_video(path, "demo")
    vdir = config.video_dir("demo", data_dir)
    recs, bad = extract_frames(info, vdir, interval_s=2.0)
    assert bad == 0
    assert recs[0].timestamp == 0.0
    assert [r.timestamp for r in recs[:4]] == [0.0, 2.0, 4.0, 6.0]
    assert len(recs) == 46
    assert all((vdir / r.frame_path).exists() for r in recs)
    assert [r.index for r in recs] == list(range(len(recs)))


def test_extraction_is_idempotent_and_preserves_other_intervals(demo_video, data_dir):
    path, _ = demo_video
    info = probe_video(path, "demo")
    vdir = config.video_dir("demo", data_dir)
    extract_frames(info, vdir, interval_s=2.0)
    files_after_2s = set((vdir / "frames").iterdir())
    extract_frames(info, vdir, interval_s=2.0)  # cached, nothing changes
    extract_frames(info, vdir, interval_s=3.0)  # new interval: adds, never deletes
    assert files_after_2s <= set((vdir / "frames").iterdir())


def test_interrupted_extraction_leaves_no_metadata(demo_video, data_dir, monkeypatch):
    path, _ = demo_video
    info = probe_video(path, "demo")
    vdir = config.video_dir("demo", data_dir)

    def boom(stage, done, total):
        if done == 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        extract_frames(info, vdir, 1.0, progress=boom)
    assert not (vdir / "metadata.json").exists()  # next run knows to redo it


def test_same_filename_different_video_gets_new_id(demo_video, data_dir, tmp_path):
    path, _ = demo_video
    info = probe_video(path, "demo")
    vdir = config.video_dir("demo", data_dir)
    extract_frames(info, vdir, 5.0)
    assert make_video_id(path, data_dir) == "demo"
    other = tmp_path / "demo.mp4"
    w = cv2.VideoWriter(str(other), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(20):
        w.write(cv2.randu(__import__("numpy").zeros((64, 64, 3), "uint8"), 0, 255))
    w.release()
    assert make_video_id(other, data_dir).startswith("demo-")
