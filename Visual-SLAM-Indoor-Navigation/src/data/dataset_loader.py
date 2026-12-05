"""Read and associate timestamped TUM RGB-D dataset files."""

from bisect import bisect_left
from dataclasses import dataclass
import math
from pathlib import Path
import warnings


@dataclass(frozen=True)
class GroundTruthPose:
    timestamp: float
    values: tuple[float, float, float, float, float, float, float]


@dataclass
class RGBDFrame:
    rgb_timestamp: float
    depth_timestamp: float
    rgb_path: Path
    depth_path: Path
    groundtruth: GroundTruthPose | None = None


def _data_lines(list_file: Path) -> list[tuple[int, str]]:
    if not list_file.is_file():
        raise FileNotFoundError(f"Dataset metadata file not found: {list_file}")

    return [
        (line_number, line.strip())
        for line_number, line in enumerate(
            list_file.read_text(encoding="utf-8").splitlines(), 1
        )
        if line.strip() and not line.lstrip().startswith("#")
    ]


def read_timestamp_file(list_file: Path) -> list[tuple[float, Path]]:
    """Read TUM timestamp/relative-path rows, ignoring comments and blanks."""
    rows = []
    for line_number, line in _data_lines(Path(list_file)):
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Invalid row {line_number} in {list_file}: {line}")
        try:
            timestamp = float(parts[0])
        except ValueError as error:
            raise ValueError(
                f"Invalid timestamp on row {line_number} in {list_file}: {parts[0]}"
            ) from error
        if not math.isfinite(timestamp):
            raise ValueError(
                f"Non-finite timestamp on row {line_number} in {list_file}"
            )
        rows.append((timestamp, Path(parts[1])))
    return rows


def read_groundtruth_file(list_file: Path) -> list[GroundTruthPose]:
    """Read TUM ground-truth rows (timestamp, translation, and quaternion)."""
    poses = []
    for line_number, line in _data_lines(Path(list_file)):
        parts = line.split()
        if len(parts) != 8:
            raise ValueError(f"Invalid row {line_number} in {list_file}: {line}")
        try:
            values = tuple(float(value) for value in parts)
        except ValueError as error:
            raise ValueError(
                f"Invalid numeric value on row {line_number} in {list_file}"
            ) from error
        if not all(math.isfinite(value) for value in values):
            raise ValueError(
                f"Non-finite numeric value on row {line_number} in {list_file}"
            )
        poses.append(GroundTruthPose(values[0], values[1:]))
    return poses


def _resolve_image_path(sequence_dir: Path, relative_path: Path) -> Path | None:
    root = sequence_dir.resolve()
    try:
        image_path = (root / relative_path).resolve()
        image_path.relative_to(root)
        if image_path.is_file():
            return image_path
    except (OSError, ValueError):
        pass

    warnings.warn(
        f"Skipping missing or invalid dataset image path: {sequence_dir / relative_path}",
        RuntimeWarning,
        stacklevel=2,
    )
    return None


def _nearest_groundtruth(
    timestamp: float, poses: list[GroundTruthPose], pose_timestamps: list[float],
    tolerance: float,
) -> GroundTruthPose | None:
    if not poses:
        return None

    index = bisect_left(pose_timestamps, timestamp)
    candidates = [
        candidate
        for candidate in (index - 1, index)
        if 0 <= candidate < len(poses)
    ]
    closest = min(candidates, key=lambda candidate: abs(pose_timestamps[candidate] - timestamp))
    if abs(pose_timestamps[closest] - timestamp) <= tolerance:
        return poses[closest]
    return None


def associate_rgb_depth(
    sequence_dir: Path, tolerance: float = 0.02
) -> list[RGBDFrame]:
    """Associate unique nearest depth frames and nearby ground-truth poses."""
    sequence_dir = Path(sequence_dir)
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")

    rgb_rows = sorted(
        read_timestamp_file(sequence_dir / "rgb.txt"), key=lambda row: row[0]
    )
    depth_rows = sorted(
        read_timestamp_file(sequence_dir / "depth.txt"), key=lambda row: row[0]
    )
    poses = sorted(
        read_groundtruth_file(sequence_dir / "groundtruth.txt"),
        key=lambda pose: pose.timestamp,
    )
    pose_timestamps = [pose.timestamp for pose in poses]
    remaining_depth_timestamps = [row[0] for row in depth_rows]
    frames = []

    for rgb_timestamp, rgb_relative_path in rgb_rows:
        if not depth_rows:
            break

        index = bisect_left(remaining_depth_timestamps, rgb_timestamp)
        candidates = [
            candidate
            for candidate in (index - 1, index)
            if 0 <= candidate < len(depth_rows)
        ]
        if not candidates:
            continue
        depth_index = min(
            candidates,
            key=lambda candidate: abs(
                remaining_depth_timestamps[candidate] - rgb_timestamp
            ),
        )
        depth_timestamp = remaining_depth_timestamps[depth_index]
        if abs(depth_timestamp - rgb_timestamp) > tolerance:
            continue

        _, depth_relative_path = depth_rows.pop(depth_index)
        remaining_depth_timestamps.pop(depth_index)
        rgb_path = _resolve_image_path(sequence_dir, rgb_relative_path)
        depth_path = _resolve_image_path(sequence_dir, depth_relative_path)
        if rgb_path is None or depth_path is None:
            continue

        frames.append(
            RGBDFrame(
                rgb_timestamp=rgb_timestamp,
                depth_timestamp=depth_timestamp,
                rgb_path=rgb_path,
                depth_path=depth_path,
                groundtruth=_nearest_groundtruth(
                    rgb_timestamp, poses, pose_timestamps, tolerance
                ),
            )
        )

    return frames
