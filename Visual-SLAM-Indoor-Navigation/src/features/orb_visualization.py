"""Drawing, displaying, and saving selected ORB visualizations."""

from pathlib import Path
from collections.abc import Sequence

import cv2
import numpy as np


def draw_keypoints(
    image_rgb: np.ndarray, keypoints: Sequence[cv2.KeyPoint]
) -> np.ndarray:
    """Return an RGB image with the ORB keypoints drawn over it."""
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    result_bgr = cv2.drawKeypoints(
        image_bgr,
        list(keypoints),
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    return cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)


def draw_matches(
    first_rgb: np.ndarray,
    first_keypoints: Sequence[cv2.KeyPoint],
    second_rgb: np.ndarray,
    second_keypoints: Sequence[cv2.KeyPoint],
    matches: Sequence[cv2.DMatch],
) -> np.ndarray:
    """Return a side-by-side RGB visualization with matching lines."""
    result_bgr = cv2.drawMatches(
        cv2.cvtColor(first_rgb, cv2.COLOR_RGB2BGR),
        list(first_keypoints),
        cv2.cvtColor(second_rgb, cv2.COLOR_RGB2BGR),
        list(second_keypoints),
        list(matches),
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)


def _save_and_show(
    image_rgb: np.ndarray,
    window_name: str,
    output_path: Path | None,
    display: bool,
) -> None:
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(output_path), image_bgr):
            raise OSError(f"Could not save visualization to {output_path}")
    if display:
        cv2.imshow(window_name, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
        cv2.destroyWindow(window_name)


def visualize_keypoints(
    image_rgb: np.ndarray,
    keypoints: Sequence[cv2.KeyPoint],
    output_path: Path | None = None,
    display: bool = False,
) -> np.ndarray:
    """Draw keypoints and optionally save or display this one selected frame."""
    result = draw_keypoints(image_rgb, keypoints)
    _save_and_show(result, "ORB keypoints", output_path, display)
    return result


def visualize_matches(
    first_rgb: np.ndarray,
    first_keypoints: Sequence[cv2.KeyPoint],
    second_rgb: np.ndarray,
    second_keypoints: Sequence[cv2.KeyPoint],
    matches: Sequence[cv2.DMatch],
    output_path: Path | None = None,
    display: bool = False,
) -> np.ndarray:
    """Draw matches and optionally save or display this selected frame pair."""
    result = draw_matches(
        first_rgb, first_keypoints, second_rgb, second_keypoints, matches
    )
    _save_and_show(result, "Consecutive ORB matches", output_path, display)
    return result
