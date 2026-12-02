import numpy as np
from src.navigation.astar import astar

def test_astar_finds_valid_path():
    grid = np.zeros((5, 5), dtype=np.uint8)
    grid[2, 1:4] = 1
    path = astar(grid, (0, 0), (4, 4))
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (4, 4)
    assert all(grid[r, c] == 0 for r, c in path)
