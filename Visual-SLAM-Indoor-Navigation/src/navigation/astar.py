"""A* on a 2D grid: 1 means blocked, 0 means traversable."""
import heapq
import math

def astar(grid, start: tuple[int, int], goal: tuple[int, int]):
    rows, cols = grid.shape
    for point in (start, goal):
        r, c = point
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(f"Out of bounds: {point}")
        if grid[r, c] != 0:
            raise ValueError(f"Blocked start/goal: {point}")
    heuristic = lambda a: math.hypot(a[0]-goal[0], a[1]-goal[1])
    frontier = [(heuristic(start), 0.0, start)]
    came, costs = {start: None}, {start: 0.0}
    moves = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    while frontier:
        _, cost, current = heapq.heappop(frontier)
        if cost > costs[current]:
            continue
        if current == goal:
            path, node = [], current
            while node is not None:
                path.append(node)
                node = came[node]
            return path[::-1]
        for dr, dc in moves:
            nxt = (current[0]+dr, current[1]+dc)
            r, c = nxt
            if not (0 <= r < rows and 0 <= c < cols) or grid[r,c] != 0:
                continue
            if dr and dc and (grid[current[0]+dr,current[1]] or grid[current[0],current[1]+dc]):
                continue
            new_cost = cost + (math.sqrt(2) if dr and dc else 1.0)
            if new_cost < costs.get(nxt, float("inf")):
                costs[nxt] = new_cost
                came[nxt] = current
                heapq.heappush(frontier, (new_cost+heuristic(nxt), new_cost, nxt))
    return None
