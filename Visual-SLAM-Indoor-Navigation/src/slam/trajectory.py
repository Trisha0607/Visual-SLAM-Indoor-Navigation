"""Trajectory plotting helper."""
from pathlib import Path
import matplotlib.pyplot as plt

def plot_trajectory(positions, output_path: Path | None = None):
    if len(positions) == 0:
        raise ValueError("No positions to plot.")
    fig, ax = plt.subplots()
    ax.plot([p[0] for p in positions], [p[1] for p in positions], marker=".")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Camera trajectory")
    ax.axis("equal")
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig
