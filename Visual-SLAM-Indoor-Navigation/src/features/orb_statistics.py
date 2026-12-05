"""Statistics records and CSV export for an ORB sequence run."""

import csv
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence


@dataclass(frozen=True)
class FrameStatistics:
    frame_index: int
    timestamp: float
    image_path: Path
    keypoint_count: int
    has_descriptors: bool
    insufficient_features: bool


@dataclass(frozen=True)
class PairStatistics:
    first_frame_index: int
    second_frame_index: int
    first_timestamp: float
    second_timestamp: float
    first_keypoint_count: int
    second_keypoint_count: int
    candidate_count: int
    good_match_count: int


@dataclass(frozen=True)
class ORBSummary:
    total_frames_processed: int
    total_keypoints_detected: int
    average_keypoints_per_frame: float
    total_consecutive_frame_pairs: int
    average_good_matches_per_pair: float
    insufficient_feature_frames: tuple[int, ...]


def make_summary(
    frame_statistics: Sequence[FrameStatistics],
    pair_statistics: Sequence[PairStatistics],
) -> ORBSummary:
    total_keypoints = sum(row.keypoint_count for row in frame_statistics)
    total_matches = sum(row.good_match_count for row in pair_statistics)
    frame_count = len(frame_statistics)
    pair_count = len(pair_statistics)
    return ORBSummary(
        total_frames_processed=frame_count,
        total_keypoints_detected=total_keypoints,
        average_keypoints_per_frame=(
            total_keypoints / frame_count if frame_count else 0.0
        ),
        total_consecutive_frame_pairs=pair_count,
        average_good_matches_per_pair=(
            total_matches / pair_count if pair_count else 0.0
        ),
        insufficient_feature_frames=tuple(
            row.frame_index
            for row in frame_statistics
            if row.insufficient_features
        ),
    )


def save_statistics_csv(
    output_dir: Path,
    frame_statistics: Sequence[FrameStatistics],
    pair_statistics: Sequence[PairStatistics],
    summary: ORBSummary,
) -> tuple[Path, Path, Path]:
    """Write per-frame, per-pair, and summary CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_csv = output_dir / "orb_frame_statistics.csv"
    pair_csv = output_dir / "orb_pair_statistics.csv"
    summary_csv = output_dir / "orb_summary.csv"

    with frame_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "frame_index",
                "timestamp",
                "image_path",
                "keypoint_count",
                "has_descriptors",
                "insufficient_features",
            ]
        )
        for row in frame_statistics:
            writer.writerow(
                [
                    row.frame_index,
                    row.timestamp,
                    row.image_path,
                    row.keypoint_count,
                    row.has_descriptors,
                    row.insufficient_features,
                ]
            )

    with pair_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "first_frame_index",
                "second_frame_index",
                "first_timestamp",
                "second_timestamp",
                "first_keypoint_count",
                "second_keypoint_count",
                "candidate_count",
                "good_match_count",
            ]
        )
        for row in pair_statistics:
            writer.writerow(
                [
                    row.first_frame_index,
                    row.second_frame_index,
                    row.first_timestamp,
                    row.second_timestamp,
                    row.first_keypoint_count,
                    row.second_keypoint_count,
                    row.candidate_count,
                    row.good_match_count,
                ]
            )

    summary_rows = [
        ("total_rgb_frames_processed", summary.total_frames_processed),
        ("total_keypoints_detected", summary.total_keypoints_detected),
        ("average_keypoints_per_frame", summary.average_keypoints_per_frame),
        ("total_consecutive_frame_pairs", summary.total_consecutive_frame_pairs),
        ("average_good_matches_per_pair", summary.average_good_matches_per_pair),
        (
            "frames_with_insufficient_features",
            ";".join(map(str, summary.insufficient_feature_frames)),
        ),
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerows(summary_rows)

    return frame_csv, pair_csv, summary_csv
