"""Timestamped RGB-D frame association starter."""
from dataclasses import dataclass
from pathlib import Path

@dataclass
class RGBDFrame:
    rgb_timestamp: float
    depth_timestamp: float
    rgb_path: Path
    depth_path: Path

def read_timestamp_file(list_file: Path) -> list[tuple[float, Path]]:
    """Read timestamp/path rows, ignoring blank and comment lines."""
    if not list_file.is_file():
        raise FileNotFoundError(list_file)
    rows = []
    for line_no, raw in enumerate(list_file.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Invalid row {line_no}: {raw}")
        rows.append((float(parts[0]), Path(parts[1])))
    return rows

def associate_rgb_depth(sequence_dir: Path, tolerance: float = 0.02) -> list[RGBDFrame]:
    """Associate each RGB timestamp with nearest depth timestamp within tolerance."""
    sequence_dir = Path(sequence_dir)
    rgb = read_timestamp_file(sequence_dir / "rgb.txt")
    depth = sorted(read_timestamp_file(sequence_dir / "depth.txt"), key=lambda x: x[0])
    result = []
    for rt, rp in rgb:
        if not depth:
            break
        dt, dp = min(depth, key=lambda item: abs(item[0] - rt))
        rgb_path, depth_path = sequence_dir / rp, sequence_dir / dp
        if abs(dt - rt) <= tolerance and rgb_path.is_file() and depth_path.is_file():
            result.append(RGBDFrame(rt, dt, rgb_path, depth_path))
    return result
