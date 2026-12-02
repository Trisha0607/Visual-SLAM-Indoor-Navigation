"""ORB keypoint detection."""
import cv2
import numpy as np

def detect_orb(image_rgb: np.ndarray, max_features: int = 1500):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.ORB_create(nfeatures=max_features)
    return detector.detectAndCompute(gray, None)
