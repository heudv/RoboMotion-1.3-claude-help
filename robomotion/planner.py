"""Wegplanung: A* auf einem Raster um Hindernisse herum, danach Kurven glätten."""

import heapq
import math

import numpy as np

CELL = 0.1
X_RANGE, Y_RANGE = (-1.0, 5.0), (-3.0, 3.0)
ROBOT_RADIUS = 0.40


def blocked(point, obstacles, margin=ROBOT_RADIUS):
    return any(math.dist(point, (x, y)) < r + margin for x, y, r in obstacles)


def line_free(a, b, obstacles):
    steps = max(2, int(math.dist(a, b) / 0.04))
    return not any(blocked(a + (b - a) * t, obstacles) for t in np.linspace(0, 1, steps))


def plan(start, goal, obstacles):
    """Liste von Wegpunkten von start nach goal, oder None, wenn kein Weg existiert."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if line_free(start, goal, obstacles):
        return [start, goal]
    origin = np.array([X_RANGE[0], Y_RANGE[0]])
    to_cell = lambda p: tuple(int(v) for v in np.round((p - origin) / CELL))
    to_point = lambda c: origin + np.array(c) * CELL
    limit = to_cell(np.array([X_RANGE[1], Y_RANGE[1]]))
    first, last = to_cell(start), to_cell(goal)
    queue, cost, parent = [(0.0, first)], {first: 0.0}, {}
    while queue:
        _, cell = heapq.heappop(queue)
        if cell == last:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nxt = (cell[0] + dx, cell[1] + dy)
            if not (0 <= nxt[0] <= limit[0] and 0 <= nxt[1] <= limit[1]):
                continue
            if nxt != last and blocked(to_point(nxt), obstacles):
                continue
            new = cost[cell] + math.hypot(dx, dy)
            if new < cost.get(nxt, math.inf):
                cost[nxt], parent[nxt] = new, cell
                heapq.heappush(queue, (new + math.dist(nxt, last), nxt))
    if last not in parent:
        return None
    cells = [last]
    while cells[-1] != first:
        cells.append(parent[cells[-1]])
    path = [start] + [to_point(c) for c in cells[-2:0:-1]] + [goal]
    short, i = [start], 0
    while i < len(path) - 1:  # überflüssige Zwischenpunkte weglassen
        j = len(path) - 1
        while j > i + 1 and not line_free(path[i], path[j], obstacles):
            j -= 1
        short.append(path[j])
        i = j
    return short
