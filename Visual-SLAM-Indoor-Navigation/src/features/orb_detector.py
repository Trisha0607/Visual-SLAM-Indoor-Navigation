"""ORB keypoint and descriptor extraction."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class DetectedFrame:
    """Features extracted from one RGB frame, without retaining its pixels."""

    frame_index: int
    timestamp: float
    image_path: Path
    keypoints: list[cv2.KeyPoint]
    descriptors: np.ndarray | None


class ORBDetector:
    """Reuse one ORB detector while processing a sequence of RGB frames."""

    def __init__(self, max_features: int = 1500) -> None:
        if max_features < 1:
            raise ValueError("max_features must be greater than zero")
        self.max_features = max_features
        self._detector = cv2.ORB_create(nfeatures=max_features)

    def detect(
        self, image_rgb: np.ndarray
    ) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
        """Return keypoints and descriptors; empty frames yield no features."""
        if image_rgb.size == 0:
            return [], None
        if image_rgb.ndim == 2:
            gray = image_rgb
        elif image_rgb.ndim == 3 and image_rgb.shape[2] == 3:
            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        else:
            raise ValueError("image_rgb must be a grayscale or 3-channel RGB image")
        keypoints, descriptors = self._detector.detectAndCompute(gray, None)
        return keypoints, descriptors


def detect_orb(
    image_rgb: np.ndarray, max_features: int = 1500
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Convenience function for detecting ORB features in a single frame."""
    return ORBDetector(max_features=max_features).detect(image_rgb)
