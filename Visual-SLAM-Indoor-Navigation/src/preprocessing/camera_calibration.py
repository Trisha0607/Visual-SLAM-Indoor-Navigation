"""Camera config loading."""
from pathlib import Path
import yaml

def load_camera_config(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cam = config.get("camera", {})
    missing = [k for k in ("fx", "fy", "cx", "cy") if cam.get(k) is None]
    if missing:
        raise ValueError("Fill camera intrinsics in config/camera_config.yaml: " + ", ".join(missing))
    return config
