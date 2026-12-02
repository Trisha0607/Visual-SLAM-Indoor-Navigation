"""Depth back-projection and point-cloud export."""
from pathlib import Path
import numpy as np

def depth_to_points(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                    depth_scale: float, stride: int = 4) -> np.ndarray:
    """Convert depth pixels to Nx3 camera-frame points in metres."""
    if depth_scale is None or depth_scale <= 0:
        raise ValueError("A verified positive depth_scale is required.")
    h, w = depth.shape[:2]
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride].astype(np.float32) / float(depth_scale)
    valid = z > 0
    z, u, v = z[valid], u[valid], v[valid]
    return np.column_stack(((u-cx)*z/fx, (v-cy)*z/fy, z)).astype(np.float32)

def transform_points(points: np.ndarray, camera_to_world: np.ndarray) -> np.ndarray:
    if camera_to_world.shape != (4, 4):
        raise ValueError("camera_to_world must be 4x4.")
    hom = np.column_stack((points, np.ones(len(points))))
    return (camera_to_world @ hom.T).T[:, :3]

def save_point_cloud(points: np.ndarray, output_path: Path) -> None:
    import open3d as o3d
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_path), cloud)
