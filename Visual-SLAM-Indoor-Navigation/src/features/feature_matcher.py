"""Hamming-distance KNN matching for consecutive ORB feature sets."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.features.orb_detector import DetectedFrame


@dataclass
class MatchResult:
    """Good descriptor matches and the number of KNN candidates examined."""

    good_matches: list[cv2.DMatch]
    candidate_count: int


@dataclass
class ConsecutiveFrameMatches:
    """Matching result tied to two adjacent processed frames."""

    first_frame: DetectedFrame
    second_frame: DetectedFrame
    result: MatchResult


def match_descriptors(
    descriptors_a: np.ndarray | None,
    descriptors_b: np.ndarray | None,
    ratio: float = 0.75,
) -> MatchResult:
    """Match ORB descriptors with Hamming KNN and Lowe's ratio test."""
    if not 0 < ratio < 1:
        raise ValueError("ratio must be greater than zero and less than one")
    if (
        descriptors_a is None
        or descriptors_b is None
        or len(descriptors_a) == 0
        or len(descriptors_b) < 2
    ):
        return MatchResult([], 0)
    if descriptors_a.ndim != 2 or descriptors_b.ndim != 2:
        raise ValueError("ORB descriptors must be two-dimensional arrays")
    if descriptors_a.shape[1] != descriptors_b.shape[1]:
        raise ValueError("Descriptor arrays must have the same descriptor width")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    candidates = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    good_matches = [
        pair[0]
        for pair in candidates
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    ]
    return MatchResult(good_matches, len(candidates))


def match_consecutive_frames(
    first_frame: DetectedFrame,
    second_frame: DetectedFrame,
    ratio: float = 0.75,
) -> ConsecutiveFrameMatches:
    """Match one frame only with the next successfully processed frame."""
    if second_frame.frame_index != first_frame.frame_index + 1:
        raise ValueError("Frames must have consecutive frame indices")
    result = match_descriptors(
        first_frame.descriptors, second_frame.descriptors, ratio=ratio
    )
    return ConsecutiveFrameMatches(first_frame, second_frame, result)
