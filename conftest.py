import pytest

from framepulse.demo import make_demo_video


@pytest.fixture(scope="session")
def demo_video(tmp_path_factory):
    """One synthetic lecture shared by all tests (generated once, ~2 s)."""
    root = tmp_path_factory.mktemp("fp_data")
    path = root / "raw" / "demo.mp4"
    truth = make_demo_video(path)
    return path, truth


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAMEPULSE_DATA", str(tmp_path))
    return tmp_path
