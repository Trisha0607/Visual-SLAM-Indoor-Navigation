"""Backward-compatible imports for image preprocessing helpers."""

from src.data.image_utils import load_depth, load_rgb

__all__ = ["load_rgb", "load_depth"]
