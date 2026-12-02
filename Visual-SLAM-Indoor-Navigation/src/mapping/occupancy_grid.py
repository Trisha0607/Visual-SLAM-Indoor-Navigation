"""Basic point projection to a 2D occupancy grid.

This starter marks observed point locations as occupied only. It does not infer
free space; add ray casting and explicit unknown-space handling before navigation.
"""
import numpy as np

def points_to_occupancy(points_world: np.ndarray, resolution: float = 0.05):
    if points_world.size == 0:
        raise ValueError("No points supplied.")
    xz = points_world[:, [0, 2]]
    minimum = xz.min(axis=0)
    maximum = xz.max(axis=0)
    shape = np.ceil((maximum - minimum) / resolution).astype(int) + 1
    grid = np.zeros((shape[1], shape[0]), dtype=np.uint8)
    idx = np.floor((xz - minimum) / resolution).astype(int)
    grid[idx[:, 1], idx[:, 0]] = 1
    return grid, minimum, resolution
