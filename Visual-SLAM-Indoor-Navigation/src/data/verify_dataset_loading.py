"""Print association results and preview one RGB-D pair."""

import argparse
from pathlib import Path
import warnings

from src.data.dataset_loader import associate_rgb_depth
from src.data.image_utils import display_rgbd_pair, load_rgbd_pair


def _find_sequence(dataset_root: Path) -> Path:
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
            f"No TUM RGB-D sequence with rgb.txt, depth.txt, and groundtruth.txt "
            f"was found in {dataset_root}"
        )
    return sequences[0]


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sequence_dir",
        nargs="?",
        type=Path,
        help="Optional path to a TUM sequence directory",
    )
    arguments = parser.parse_args()
    sequence_dir = arguments.sequence_dir or _find_sequence(
        project_root / "dataset" / "tum_rgbd"
    )

    frames = associate_rgb_depth(sequence_dir)
    print(f"Successfully associated RGB-D frames: {len(frames)}")
    if not frames:
        raise RuntimeError(f"No valid RGB-D frames found in {sequence_dir}")

    for frame in frames:
        try:
            rgb, depth = load_rgbd_pair(frame.rgb_path, frame.depth_path)
        except (FileNotFoundError, ImportError) as error:
            warnings.warn(f"Unable to load RGB-D pair: {error}", RuntimeWarning)
            if isinstance(error, ImportError):
                raise
        else:
            print(f"Previewing RGB: {frame.rgb_path}")
            print(f"Previewing depth: {frame.depth_path}")
            display_rgbd_pair(rgb, depth)
            break
    else:
        raise RuntimeError("Associated frames exist, but none could be decoded")


if __name__ == "__main__":
    main()
