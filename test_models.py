import pytest
from pydantic import ValidationError

from framepulse.models import FrameRecord


def test_frame_record_validation():
    FrameRecord(video_id="v", index=0, filename="f.jpg", frame_path="frames/f.jpg", timestamp=1.5)
    with pytest.raises(ValidationError):
        FrameRecord(video_id="v", index=0, filename="f.jpg", frame_path="x", timestamp=-1)
    with pytest.raises(ValidationError):
        FrameRecord(video_id="v", index=0, filename="f.jpg", frame_path="x", timestamp="abc")
