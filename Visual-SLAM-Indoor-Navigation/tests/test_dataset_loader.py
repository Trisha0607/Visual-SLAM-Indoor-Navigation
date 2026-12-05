from pathlib import Path

import pytest

from src.data.dataset_loader import (
    associate_rgb_depth,
    read_groundtruth_file,
    read_timestamp_file,
)


def test_timestamp_and_groundtruth_files_are_parsed(tmp_path: Path):
    timestamps = tmp_path / "rgb.txt"
    timestamps.write_text(
        "# timestamp filename\n\n1.0 rgb/one.png\n", encoding="utf-8"
    )
    groundtruth = tmp_path / "groundtruth.txt"
    groundtruth.write_text(
        "# timestamp tx ty tz qx qy qz qw\n"
        "1.0 0 1 2 0 0 0 1\n",
        encoding="utf-8",
    )

    assert read_timestamp_file(timestamps) == [(1.0, Path("rgb/one.png"))]
    pose = read_groundtruth_file(groundtruth)[0]
    assert pose.timestamp == 1.0
    assert pose.values == (0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0)


def test_association_uses_each_depth_frame_once_and_nearest_pose(tmp_path: Path):
    (tmp_path / "rgb").mkdir()
    (tmp_path / "depth").mkdir()
    (tmp_path / "rgb.txt").write_text(
        "1.000 rgb/one.png\n1.006 rgb/two.png\n", encoding="utf-8"
    )
    (tmp_path / "depth.txt").write_text(
        "1.002 depth/one.png\n", encoding="utf-8"
    )
    (tmp_path / "groundtruth.txt").write_text(
        "1.001 0 0 0 0 0 0 1\n", encoding="utf-8"
    )
    (tmp_path / "rgb" / "one.png").touch()
    (tmp_path / "rgb" / "two.png").touch()
    (tmp_path / "depth" / "one.png").touch()

    frames = associate_rgb_depth(tmp_path, tolerance=0.01)

    assert len(frames) == 1
    assert frames[0].rgb_timestamp == 1.0
    assert frames[0].depth_timestamp == 1.002
    assert frames[0].groundtruth is not None
    assert frames[0].groundtruth.timestamp == 1.001


def test_missing_image_is_skipped_with_warning(tmp_path: Path):
    (tmp_path / "rgb.txt").write_text("1.0 rgb/missing.png\n", encoding="utf-8")
    (tmp_path / "depth.txt").write_text("1.0 depth/missing.png\n", encoding="utf-8")
    (tmp_path / "groundtruth.txt").write_text(
        "1.0 0 0 0 0 0 0 1\n", encoding="utf-8"
    )

    with pytest.warns(RuntimeWarning, match="missing or invalid"):
        frames = associate_rgb_depth(tmp_path)

    assert frames == []


def test_missing_metadata_file_is_reported(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="rgb.txt"):
        associate_rgb_depth(tmp_path)
