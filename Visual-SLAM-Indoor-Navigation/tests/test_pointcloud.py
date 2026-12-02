import numpy as np
from src.mapping.pointcloud import depth_to_points

def test_depth_back_projection():
    depth = np.full((4, 4), 1000, dtype=np.uint16)
    points = depth_to_points(depth, 100, 100, 1.5, 1.5, 1000, stride=1)
    assert points.shape == (16, 3)
    assert np.allclose(points[:, 2], 1.0)
