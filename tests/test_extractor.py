"""Integration tests for frame extraction using data/ videos."""

import json
import shutil
import tempfile
from pathlib import Path

import pytest

from frame_extractor.extractor import FrameExtractor
from frame_extractor.video import get_video_info

TEST_VIDEO = Path("data/taian/extracted/DJI_20260207164314_0004_D_60fps_skip_hevc.mp4")


@pytest.fixture(scope="module")
def video_available():
    """Skip tests if test video doesn't exist."""
    if not TEST_VIDEO.exists():
        pytest.skip(f"Test video not found: {TEST_VIDEO}")
    return True


@pytest.fixture
def tmp_output():
    """Create temporary output directory."""
    d = tempfile.mkdtemp(prefix="frame_extractor_test_")
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


@pytest.mark.usefixtures("video_available")
def test_get_video_info():
    """Test reading video metadata."""
    info = get_video_info(str(TEST_VIDEO))
    assert info.resolution[0] > 0
    assert info.resolution[1] > 0
    assert info.fps > 0
    assert info.duration_sec > 0
    assert info.total_frames > 0


@pytest.mark.usefixtures("video_available")
def test_timed_mode_extract(tmp_output):
    """Test timed extraction produces output with metadata."""
    extractor = FrameExtractor(
        mode="timed",
        interval_sec=2.0,
    )
    frames = extractor.extract(
        input_path=str(TEST_VIDEO),
        output_dir=str(tmp_output),
        fmt="png",
    )

    assert len(frames) > 0, "Should extract at least one frame"

    meta_path = tmp_output / "metadata.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert len(meta) == len(frames)

    for entry in meta:
        assert "filename" in entry
        assert "timestamp_sec" in entry
        assert "brisque_score" in entry
        assert "original_frame_idx" in entry

    report_path = tmp_output / "report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text())
    assert report["mode"] == "timed"
    assert report["total_frames_extracted"] == len(frames)


@pytest.mark.usefixtures("video_available")
def test_overlap_mode_extract(tmp_output):
    """Test overlap extraction produces output with IoU data."""
    extractor = FrameExtractor(
        mode="overlap",
        target_iou=0.65,
        iou_tolerance=0.1,
        max_frames=5,
    )
    frames = extractor.extract(
        input_path=str(TEST_VIDEO),
        output_dir=str(tmp_output),
        fmt="png",
    )

    assert len(frames) > 0, "Should extract at least one frame"

    meta_path = tmp_output / "metadata.json"
    meta = json.loads(meta_path.read_text())
    assert len(meta) == len(frames)

    if len(meta) > 1:
        for entry in meta[1:]:
            assert entry["iou_with_prev"] is not None


@pytest.mark.usefixtures("video_available")
def test_output_frame_files_exist(tmp_output):
    """Test that output frame files are actually written."""
    extractor = FrameExtractor(mode="timed", interval_sec=5.0)
    frames = extractor.extract(
        input_path=str(TEST_VIDEO),
        output_dir=str(tmp_output),
        fmt="png",
    )

    for f in frames:
        assert f.path.exists(), f"Output frame missing: {f.path}"
