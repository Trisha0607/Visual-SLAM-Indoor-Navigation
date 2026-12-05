from pathlib import Path

import numpy as np
import pytest

from src.data.dataset_loader import RGBDFrame, associate_rgb_depth
from src.data.image_utils import load_rgb
from src.features.feature_matcher import match_descriptors
from src.features.orb_detector import ORBDetector
from src.features.run_orb_pipeline import run_orb_pipeline


@pytest.fixture(scope="module")
def tum_rgbd_frames() -> list[RGBDFrame]:
    dataset_root = Path(__file__).resolve().parents[1] / "dataset" / "tum_rgbd"
    if not dataset_root.is_dir():
        pytest.skip("The local TUM RGB-D dataset is not available")

    sequences = sorted(
        directory
        for directory in dataset_root.iterdir()
        if directory.is_dir() and (directory / "rgb.txt").is_file()
    )
    for sequence in sequences:
        try:
            frames = associate_rgb_depth(sequence)
        except FileNotFoundError:
            continue
        if len(frames) >= 3:
            return frames
    pytest.skip("No local TUM sequence has at least three associated RGB-D frames")


def test_orb_detection_extracts_keypoints_and_descriptors(
    tum_rgbd_frames: list[RGBDFrame],
):
    image = load_rgb(tum_rgbd_frames[0].rgb_path)
    keypoints, descriptors = ORBDetector(max_features=400).detect(image)

    assert keypoints
    assert descriptors is not None
    assert descriptors.shape == (len(keypoints), 32)
    assert len(keypoints) <= 400


def test_feature_matching_uses_real_consecutive_frames(
    tum_rgbd_frames: list[RGBDFrame],
):
    detector = ORBDetector(max_features=500)
    first_keypoints, first_descriptors = detector.detect(
        load_rgb(tum_rgbd_frames[0].rgb_path)
    )
    second_keypoints, second_descriptors = detector.detect(
        load_rgb(tum_rgbd_frames[1].rgb_path)
    )

    result = match_descriptors(first_descriptors, second_descriptors)

    assert first_keypoints and second_keypoints
    assert result.candidate_count > 0
    assert all(match.distance >= 0 for match in result.good_matches)
    assert len(result.good_matches) <= result.candidate_count


def test_pipeline_processes_multiple_consecutive_real_frames(
    tum_rgbd_frames: list[RGBDFrame], tmp_path: Path, capsys
):
    summary, frame_rows, pair_rows = run_orb_pipeline(
        tum_rgbd_frames[:3],
        output_dir=tmp_path,
        max_features=300,
        visualize_frames={1},
        visualize_pairs={(1, 2)},
    )

    output = capsys.readouterr().out
    assert "Processing frame 1/3" in output
    assert "Processing frame 3/3" in output
    assert summary.total_frames_processed == 3
    assert summary.total_consecutive_frame_pairs == 2
    assert len(frame_rows) == 3
    assert [(row.first_frame_index, row.second_frame_index) for row in pair_rows] == [
        (1, 2),
        (2, 3),
    ]
    assert (tmp_path / "orb_frame_statistics.csv").is_file()
    assert (tmp_path / "orb_pair_statistics.csv").is_file()
    assert (tmp_path / "orb_summary.csv").is_file()
    assert (tmp_path / "visualizations" / "frame_0001_keypoints.png").is_file()
    assert (tmp_path / "visualizations" / "matches_0001_0002.png").is_file()


def test_missing_descriptors_produce_no_matches(
    tum_rgbd_frames: list[RGBDFrame],
):
    image = load_rgb(tum_rgbd_frames[0].rgb_path)
    _, descriptors = ORBDetector(max_features=200).detect(image)

    result = match_descriptors(None, descriptors)

    assert result.good_matches == []
    assert result.candidate_count == 0


def test_empty_image_returns_no_features():
    keypoints, descriptors = ORBDetector().detect(np.empty((0, 0, 3), dtype=np.uint8))

    assert keypoints == []
    assert descriptors is None
