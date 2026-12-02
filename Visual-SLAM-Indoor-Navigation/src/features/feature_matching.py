"""ORB descriptor matching."""
import cv2

def match_orb(descriptors_a, descriptors_b, ratio: float = 0.75):
    if descriptors_a is None or descriptors_b is None:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    return [pair[0] for pair in pairs
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
