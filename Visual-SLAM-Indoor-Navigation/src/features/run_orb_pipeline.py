"""Run ORB detection and consecutive-frame matching on a TUM sequence."""

import argparse
from pathlib import Path
import warnings
from collections.abc import Sequence

from src.data.dataset_loader import RGBDFrame, associate_rgb_depth
from src.data.image_utils import load_rgb
from src.features.feature_matcher import match_consecutive_frames
from src.features.orb_detector import DetectedFrame, ORBDetector
from src.features.orb_statistics import (
    FrameStatistics,
    ORBSummary,
    PairStatistics,
    make_summary,
    save_statistics_csv,
)
from src.features.orb_visualization import visualize_keypoints, visualize_matches


def _parse_frame_indices(value: str) -> set[int]:
    if not value.strip():
        return set()
    try:
        indices = {int(part.strip()) for part in value.split(",")}
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Enter comma-separated positive frame numbers"
        ) from error
    if any(index < 1 for index in indices):
        raise argparse.ArgumentTypeError("Frame numbers must be positive")
    return indices


def _parse_frame_pairs(value: str) -> set[tuple[int, int]]:
    if not value.strip():
        return set()
    pairs = set()
    try:
        for item in value.split(","):
            first, second = (int(part.strip()) for part in item.split("-", 1))
            if first < 1 or second != first + 1:
                raise ValueError
            pairs.add((first, second))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Enter consecutive pairs such as 1-2,2-3"
        ) from error
    return pairs


def _find_sequence(dataset_root: Path) -> Path:
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"TUM dataset directory not found: {dataset_root}")
    sequences = sorted(
        directory
        for directory in dataset_root.iterdir()
        if directory.is_dir()
        and all(
            (directory / filename).is_file()
            for filename in ("rgb.txt", "depth.txt", "groundtruth.txt")
        )
    )
    if not sequences:
        raise FileNotFoundError(
            f"No complete TUM sequence found in {dataset_root}"
        )
    return sequences[0]


def run_orb_pipeline(
    frames: Sequence[RGBDFrame],
    output_dir: Path,
    max_features: int = 1500,
    ratio_test: float = 0.75,
    minimum_features: int = 2,
    visualize_frames: set[int] | None = None,
    visualize_pairs: set[tuple[int, int]] | None = None,
    show_visualizations: bool = False,
) -> tuple[ORBSummary, list[FrameStatistics], list[PairStatistics]]:
    """Process RGB frames sequentially and retain only adjacent image pixels."""
    if minimum_features < 1:
        raise ValueError("minimum_features must be greater than zero")
    visualize_frames = visualize_frames or set()
    visualize_pairs = visualize_pairs or set()

    detector = ORBDetector(max_features=max_features)
    frame_statistics: list[FrameStatistics] = []
    pair_statistics: list[PairStatistics] = []
    previous_features: DetectedFrame | None = None
    previous_rgb = None
    total_frames = len(frames)

    for candidate_index, dataset_frame in enumerate(frames, start=1):
        print(f"Processing frame {candidate_index}/{total_frames}", flush=True)
        try:
            current_rgb = load_rgb(dataset_frame.rgb_path)
        except (FileNotFoundError, OSError) as error:
            warnings.warn(
                f"Skipping unreadable RGB frame {dataset_frame.rgb_path}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        frame_index = len(frame_statistics) + 1
        keypoints, descriptors = detector.detect(current_rgb)
        current_features = DetectedFrame(
            frame_index=frame_index,
            timestamp=dataset_frame.rgb_timestamp,
            image_path=dataset_frame.rgb_path,
            keypoints=keypoints,
            descriptors=descriptors,
        )
        insufficient = (
            len(keypoints) < minimum_features or descriptors is None
        )
        frame_statistics.append(
            FrameStatistics(
                frame_index=frame_index,
                timestamp=dataset_frame.rgb_timestamp,
                image_path=dataset_frame.rgb_path,
                keypoint_count=len(keypoints),
                has_descriptors=descriptors is not None,
                insufficient_features=insufficient,
            )
        )

        if frame_index in visualize_frames:
            visualize_keypoints(
                current_rgb,
                keypoints,
                output_path=Path(output_dir)
                / "visualizations"
                / f"frame_{frame_index:04d}_keypoints.png",
                display=show_visualizations,
            )

        if previous_features is not None and previous_rgb is not None:
            consecutive_matches = match_consecutive_frames(
                previous_features, current_features, ratio=ratio_test
            )
            matches = consecutive_matches.result.good_matches
            pair_statistics.append(
                PairStatistics(
                    first_frame_index=previous_features.frame_index,
                    second_frame_index=current_features.frame_index,
                    first_timestamp=previous_features.timestamp,
                    second_timestamp=current_features.timestamp,
                    first_keypoint_count=len(previous_features.keypoints),
                    second_keypoint_count=len(current_features.keypoints),
                    candidate_count=consecutive_matches.result.candidate_count,
                    good_match_count=len(matches),
                )
            )
            selected_pair = (
                previous_features.frame_index,
                current_features.frame_index,
            )
            if selected_pair in visualize_pairs:
                visualize_matches(
                    previous_rgb,
                    previous_features.keypoints,
                    current_rgb,
                    current_features.keypoints,
                    matches,
                    output_path=Path(output_dir)
                    / "visualizations"
                    / f"matches_{selected_pair[0]:04d}_{selected_pair[1]:04d}.png",
                    display=show_visualizations,
                )

        previous_features = current_features
        previous_rgb = current_rgb

    summary = make_summary(frame_statistics, pair_statistics)
    csv_paths = save_statistics_csv(
        Path(output_dir), frame_statistics, pair_statistics, summary
    )
    print("\nORB pipeline summary")
    print(f"RGB frames processed: {summary.total_frames_processed}")
    print(f"Total keypoints: {summary.total_keypoints_detected}")
    print(f"Average keypoints per frame: {summary.average_keypoints_per_frame:.2f}")
    print(f"Consecutive frame pairs: {summary.total_consecutive_frame_pairs}")
    print(
        f"Average good matches per pair: "
        f"{summary.average_good_matches_per_pair:.2f}"
    )
    print(
        f"Frames with insufficient features (<{minimum_features}): "
        f"{list(summary.insufficient_feature_frames)}"
    )
    for csv_path in csv_paths:
        print(f"Saved statistics: {csv_path}")
    return summary, frame_statistics, pair_statistics


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequence-dir",
        type=Path,
        help="TUM sequence directory (defaults to the first sequence under dataset/tum_rgbd)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/features/orb_day2"),
        help="Directory for CSV statistics and selected visualizations",
    )
    parser.add_argument("--max-features", type=int, default=1500)
    parser.add_argument("--ratio-test", type=float, default=0.75)
    parser.add_argument("--minimum-features", type=int, default=2)
    parser.add_argument(
        "--visualize-frames",
        type=_parse_frame_indices,
        default=set(),
        metavar="N,N",
        help="Selected one-based frames whose keypoints should be saved",
    )
    parser.add_argument(
        "--visualize-pairs",
        type=_parse_frame_pairs,
        default=set(),
        metavar="N-N,N-N",
        help="Selected consecutive one-based pairs, for example 1-2,2-3",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display selected visualizations one at a time as they are saved",
    )
    arguments = parser.parse_args()

    sequence_dir = arguments.sequence_dir or _find_sequence(
        project_root / "dataset" / "tum_rgbd"
    )
    print(f"TUM sequence: {sequence_dir}")
    frames = associate_rgb_depth(sequence_dir)
    print(f"Valid associated RGB-D frames: {len(frames)}")
    if not frames:
        raise RuntimeError(f"No valid RGB-D frames found in {sequence_dir}")

    run_orb_pipeline(
        frames,
        output_dir=arguments.output_dir,
        max_features=arguments.max_features,
        ratio_test=arguments.ratio_test,
        minimum_features=arguments.minimum_features,
        visualize_frames=arguments.visualize_frames,
        visualize_pairs=arguments.visualize_pairs,
        show_visualizations=arguments.show,
    )


if __name__ == "__main__":
    main()
