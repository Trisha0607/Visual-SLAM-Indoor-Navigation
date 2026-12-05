"""Image loading and preview helpers for RGB-D frames."""

from pathlib import Path

import numpy as np


def _read_image(path: Path, flags: int) -> np.ndarray:
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    try:
        import cv2
    except ImportError as error:
        raise ImportError(
            "OpenCV is required to load dataset images. Install project "
            "dependencies with: python -m pip install -r requirements.txt"
        ) from error

    image = cv2.imread(str(image_path), flags)
    if image is None:
        raise FileNotFoundError(f"Cannot decode image file: {image_path}")
    return image


def load_rgb(path: Path) -> np.ndarray:
    """Load an RGB image as a NumPy array in RGB channel order."""
    import cv2

    image = _read_image(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_depth(path: Path) -> np.ndarray:
    """Load a depth image without changing its original bit depth."""
    import cv2

    return _read_image(path, cv2.IMREAD_UNCHANGED)


def load_rgbd_pair(rgb_path: Path, depth_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one associated RGB and depth image pair."""
    return load_rgb(rgb_path), load_depth(depth_path)


def display_rgbd_pair(rgb: np.ndarray, depth: np.ndarray) -> None:
    """Display RGB and depth arrays side by side using Matplotlib."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "Matplotlib is required to display dataset images. Install project "
            "dependencies with: python -m pip install -r requirements.txt"
        ) from error

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    axes[0].axis("off")
    depth_view = axes[1].imshow(np.ma.masked_equal(depth, 0), cmap="viridis")
    axes[1].set_title("Depth")
    axes[1].axis("off")
    figure.colorbar(depth_view, ax=axes[1], label="Depth value")
    figure.tight_layout()
    plt.show()
