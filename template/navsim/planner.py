"""Miner-side path planning: A* on a 2 m occupancy grid at a cruise altitude, then climb / descend.

Buildings taller than the cruise altitude minus a safety margin are obstacles (inflated by a
clearance); lower ones are flown over. The grid path is pruned to line-of-sight waypoints.
"""

from __future__ import annotations

import heapq
import math

from template.navsim.world import AREA_HALF, Landmark, Scene

RES = 2.0
CLEAR = 4.0  # horizontal clearance around obstacles
VMARGIN = 6.0  # fly at least this much above buildings we cross


def _grid(scene: Scene, cruise: float, ignore: set[str]) -> tuple[list[list[bool]], int]:
    n = int(2 * (AREA_HALF + 20) / RES)
    occ = [[False] * n for _ in range(n)]
    for lm in scene.buildings:
        if lm.id in ignore or lm.height + VMARGIN <= cruise:
            continue
        x0, x1, y0, y1, _h = lm.box()
        i0, i1 = _idx(x0 - CLEAR, n), _idx(x1 + CLEAR, n)
        j0, j1 = _idx(y0 - CLEAR, n), _idx(y1 + CLEAR, n)
        for i in range(max(0, i0), min(n, i1 + 1)):
            row = occ[i]
            for j in range(max(0, j0), min(n, j1 + 1)):
                row[j] = True
    return occ, n


def _idx(v: float, n: int) -> int:
    return int(round((v + AREA_HALF + 20) / RES))


def _pos(i: int) -> float:
    return i * RES - (AREA_HALF + 20)


def _astar(occ: list[list[bool]], n: int, s: tuple[int, int], g: tuple[int, int]) -> list[tuple[int, int]] | None:
    if occ[s[0]][s[1]] or occ[g[0]][g[1]]:
        return None
    nbrs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
    openq = [(0.0, s)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    cost = {s: 0.0}
    while openq:
        _f, cur = heapq.heappop(openq)
        if cur == g:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        for di, dj, c in nbrs:
            ni, nj = cur[0] + di, cur[1] + dj
            if not (0 <= ni < n and 0 <= nj < n) or occ[ni][nj]:
                continue
            nc = cost[cur] + c
            if nc < cost.get((ni, nj), 1e18):
                cost[(ni, nj)] = nc
                came[(ni, nj)] = cur
                heapq.heappush(openq, (nc + math.hypot(g[0] - ni, g[1] - nj), (ni, nj)))
    return None


def _line_free(occ: list[list[bool]], a: tuple[int, int], b: tuple[int, int]) -> bool:
    steps = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
    for k in range(steps + 1):
        t = k / steps
        i = int(round(a[0] + (b[0] - a[0]) * t))
        j = int(round(a[1] + (b[1] - a[1]) * t))
        if occ[i][j]:
            return False
    return True


def _prune(occ: list[list[bool]], path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out = [path[0]]
    k = 0
    while k < len(path) - 1:
        m = len(path) - 1
        while m > k + 1 and not _line_free(occ, path[k], path[m]):
            m -= 1
        out.append(path[m])
        k = m
    return out


def plan(scene: Scene, goal: tuple[float, float, float], target: Landmark | None) -> list[list[float]]:
    """Waypoints from scene.start to goal. Raises RuntimeError if no path is found."""
    sx, sy, sz = scene.start
    gx, gy, gz = goal
    over_target = target is not None and target.obstacle and target.contains_xy(gx, gy, margin=1.0)
    tallest_needed = (target.height if over_target else 0.0)
    for cruise in (max(20.0, gz + 3.0, tallest_needed + VMARGIN), 35.0, 50.0, 70.0, 100.0):
        if cruise < gz:
            continue
        ignore = {target.id} if over_target else set()
        occ, n = _grid(scene, cruise, ignore)
        s = (_idx(sx, n), _idx(sy, n))
        g = (_idx(gx, n), _idx(gy, n))
        if over_target:
            # the target roof itself must be clear at cruise altitude
            if target.height + 1.0 > cruise:
                continue
        path = _astar(occ, n, s, g)
        if path is None:
            continue
        pts = _prune(occ, path)
        wps = [[sx, sy, cruise]]
        for i, j in pts[1:-1]:
            wps.append([_pos(i), _pos(j), cruise])
        wps.append([gx, gy, cruise])
        wps.append([gx, gy, gz])
        return [[round(a, 2), round(b, 2), round(c, 2)] for a, b, c in wps]
    raise RuntimeError("no collision-free path found")
