"""Tests for sampled video color analysis."""
import cv2
import numpy as np
import pytest

from backend.services import video_service


class FakeVideoCapture:
    def __init__(self, frames, fps=10.0):
        self.frames = list(frames)
        self.fps = fps
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 0
        return 0

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


def test_video_analysis_samples_frames_and_handles_missing_metadata(monkeypatch):
    capture = FakeVideoCapture(
        [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(5)]
    )
    monkeypatch.setattr(video_service.cv2, "VideoCapture", lambda _: capture)
    monkeypatch.setattr(video_service, "preprocess_frame", lambda frame: frame)
    monkeypatch.setattr(video_service, "detect_colors", lambda *a, **kw: {"red": [1]})
    monkeypatch.setattr(
        video_service,
        "extract_dominant_colors",
        lambda *a, **kw: [{"hex": "#FF0000", "percentage": 100}],
    )

    result = video_service.analyze_video("sample.mp4", sample_every_n_frames=2)

    assert result["total_frames"] == 5
    assert result["processed_frames"] == 3
    assert [frame["frame_index"] for frame in result["frame_results"]] == [0, 2, 4]
    assert result["frame_results"][0]["detections"] == {"red": 1}
    assert capture.released


def test_video_analysis_releases_capture_when_processing_fails(monkeypatch):
    capture = FakeVideoCapture([np.zeros((32, 32, 3), dtype=np.uint8)])
    monkeypatch.setattr(video_service.cv2, "VideoCapture", lambda _: capture)
    monkeypatch.setattr(
        video_service, "preprocess_frame", lambda _: (_ for _ in ()).throw(RuntimeError("bad frame"))
    )

    with pytest.raises(RuntimeError, match="bad frame"):
        video_service.analyze_video("sample.mp4")
    assert capture.released


def test_video_analysis_rejects_invalid_sampling_interval():
    with pytest.raises(ValueError, match="sample_every_n_frames"):
        video_service.analyze_video("sample.mp4", sample_every_n_frames=0)


def test_video_analysis_rejects_video_without_decodable_frames(monkeypatch):
    capture = FakeVideoCapture([])
    capture.fps = float("nan")
    monkeypatch.setattr(video_service.cv2, "VideoCapture", lambda _: capture)

    with pytest.raises(ValueError, match="No frames could be decoded"):
        video_service.analyze_video("empty.mp4")
    assert capture.released
