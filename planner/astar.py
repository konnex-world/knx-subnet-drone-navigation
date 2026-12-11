"""Miner-side path planning: A* on a 2 m occupancy grid at a cruise altitude, then climb / descend.

Buildings taller than the cruise altitude minus a safety margin are obstacles (inflated by a
clearance); lower ones are flown over. The grid path is pruned to line-of-sight waypoints.
Polygon footprints (OSM scenes) are rasterized exactly: a cell is blocked when its centre is inside
the footprint or within CLEAR of its outline. The grid spans the scene's own area_half.
"""

from __future__ import annotations

import heapq
import math

from typing import Any

from planner import geom
from planner.augment import nfz_bbox, nfz_contains
from planner.world import Landmark, Scene

RES = 2.0
CLEAR = 4.0  # horizontal clearance around obstacles
VMARGIN = 6.0  # fly at least this much above buildings we cross
NFZ_MARGIN = 4.0  # keep this far from no-fly zones (they apply at every altitude)


def _footprints(scene: Scene, half: float, n: int) -> dict[str, list[tuple[int, int]]]:
    """Grid cells (inflated by CLEAR) of every building; computed once per scene."""
    key = ("planner_cells", half, n)
    if key in scene.cache:
        return scene.cache[key]
    out: dict[str, list[tuple[int, int]]] = {}
    for lm in scene.buildings:
        x0, x1, y0, y1, _h = lm.box()
        i0, i1 = _idx(x0 - CLEAR, half), _idx(x1 + CLEAR, half)
        j0, j1 = _idx(y0 - CLEAR, half), _idx(y1 + CLEAR, half)
        cells = []
        for i in range(max(0, i0), min(n, i1 + 1)):
            for j in range(max(0, j0), min(n, j1 + 1)):
                if lm.poly is None or geom.dist_point_poly(_pos(i, half), _pos(j, half), lm.poly) <= CLEAR:
                    cells.append((i, j))
        out[lm.id] = cells
    scene.cache[key] = out
    return out


def _nfz_cells(zones: list[dict[str, Any]], half: float, n: int, margin: float) -> list[tuple[int, int]]:
    out = []
    for z in zones:
        x0, y0, x1, y1 = nfz_bbox(z)
        for i in range(max(0, _idx(x0 - margin, half)), min(n, _idx(x1 + margin, half) + 1)):
            for j in range(max(0, _idx(y0 - margin, half)), min(n, _idx(y1 + margin, half) + 1)):
                if nfz_contains(z, _pos(i, half), _pos(j, half), margin):
                    out.append((i, j))
    return out


def _grid(scene: Scene, cruise: float, ignore: set[str],
          nfz: list[tuple[int, int]] | None = None) -> tuple[list[list[bool]], int]:
    half = scene.area_half
    n = int(2 * (half + 20) / RES)
    occ = [[False] * n for _ in range(n)]
    cells = _footprints(scene, half, n)
    for lm in scene.buildings:
        if lm.id in ignore or lm.height + VMARGIN <= cruise:
            continue
        for i, j in cells[lm.id]:
            occ[i][j] = True
    for i, j in nfz or ():
        occ[i][j] = True
    return occ, n


def _idx(v: float, half: float) -> int:
    return int(round((v + half + 20) / RES))


def _pos(i: int, half: float) -> float:
    return i * RES - (half + 20)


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


def plan(scene: Scene, goal: tuple[float, float, float], target: Landmark | None,
         no_fly: list[dict[str, Any]] | None = None, nfz_margin: float = NFZ_MARGIN) -> list[list[float]]:
    """Waypoints from scene.start to goal, around no-fly zones (any altitude). Tries the lowest cruise
    altitude first (shorter climb, weaker wind). Raises RuntimeError if no path is found."""
    sx, sy, sz = scene.start
    gx, gy, gz = goal
    over_target = target is not None and target.obstacle and target.contains_xy(gx, gy, margin=1.0)
    tallest_needed = (target.height if over_target else 0.0)
    half = scene.area_half
    nfz = _nfz_cells(no_fly or [], half, int(2 * (half + 20) / RES), nfz_margin)
    for cruise in (max(20.0, gz + 3.0, tallest_needed + VMARGIN), 35.0, 50.0, 70.0, 100.0, 150.0, 200.0):
        if cruise < gz:
            continue
        ignore = {target.id} if over_target else set()
        occ, n = _grid(scene, cruise, ignore, nfz)
        s = (_idx(sx, half), _idx(sy, half))
        g = (_idx(gx, half), _idx(gy, half))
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
            wps.append([_pos(i, half), _pos(j, half), cruise])
        wps.append([gx, gy, cruise])
        wps.append([gx, gy, gz])
        return [[round(a, 2), round(b, 2), round(c, 2)] for a, b, c in wps]
    raise RuntimeError("no collision-free path found")
