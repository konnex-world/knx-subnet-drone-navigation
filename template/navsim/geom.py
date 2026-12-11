"""Small pure-Python 2-D geometry for polygon footprints (no shapely / numpy needed).

Polygons are lists of [x, y] vertices, not closed (first != last), counter-clockwise after
`normalize`. Everything here is O(vertices) per call and deterministic.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Pt = Sequence[float]


def area(poly: Sequence[Pt]) -> float:
    """Signed area (positive for counter-clockwise)."""
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i][0], poly[i][1]
        x1, y1 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        s += x0 * y1 - x1 * y0
    return s / 2.0


def normalize(poly: Sequence[Pt]) -> list[list[float]]:
    pts = [[float(p[0]), float(p[1])] for p in poly]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    # drop consecutive duplicates
    out: list[list[float]] = []
    for p in pts:
        if not out or abs(p[0] - out[-1][0]) > 1e-6 or abs(p[1] - out[-1][1]) > 1e-6:
            out.append(p)
    if len(out) > 2 and abs(out[0][0] - out[-1][0]) < 1e-6 and abs(out[0][1] - out[-1][1]) < 1e-6:
        out.pop()
    if len(out) >= 3 and area(out) < 0:
        out.reverse()
    return out


def bbox(poly: Sequence[Pt]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), max(xs), min(ys), max(ys)


def centroid(poly: Sequence[Pt]) -> tuple[float, float]:
    a = area(poly)
    if abs(a) < 1e-9:
        return sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)
    cx = cy = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i][0], poly[i][1]
        x1, y1 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        c = x0 * y1 - x1 * y0
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    return cx / (6 * a), cy / (6 * a)


def point_in_poly(x: float, y: float, poly: Sequence[Pt]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i][0], poly[i][1]
        xj, yj = poly[j][0], poly[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def dist_point_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L <= 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def dist_to_boundary(x: float, y: float, poly: Sequence[Pt]) -> float:
    n = len(poly)
    return min(dist_point_seg(x, y, poly[i][0], poly[i][1], poly[(i + 1) % n][0], poly[(i + 1) % n][1])
               for i in range(n))


def dist_point_poly(x: float, y: float, poly: Sequence[Pt]) -> float:
    """0 inside, else distance to the boundary."""
    if point_in_poly(x, y, poly):
        return 0.0
    return dist_to_boundary(x, y, poly)


def gap(a: Sequence[Pt], b: Sequence[Pt]) -> float:
    """Shortest distance between two polygons (0 if they touch or overlap)."""
    if point_in_poly(a[0][0], a[0][1], b) or point_in_poly(b[0][0], b[0][1], a):
        return 0.0
    best = math.inf
    for p in a:
        best = min(best, dist_to_boundary(p[0], p[1], b))
    for p in b:
        best = min(best, dist_to_boundary(p[0], p[1], a))
    return best


def interior_point(poly: Sequence[Pt], step: float | None = None) -> tuple[float, float]:
    """A point well inside the polygon (approximate pole of inaccessibility: grid search + refine).
    Used as the landmark anchor: roof / landing goals are placed here, never outside an L-shape."""
    x0, x1, y0, y1 = bbox(poly)
    c = centroid(poly)
    if point_in_poly(c[0], c[1], poly):
        best, best_d = c, dist_to_boundary(c[0], c[1], poly)
    else:
        best, best_d = c, -1.0
    size = max(x1 - x0, y1 - y0, 1e-6)
    h = step or size / 16.0
    for _ in range(3):
        xs = int((x1 - x0) / h) + 1
        ys = int((y1 - y0) / h) + 1
        for i in range(xs + 1):
            for j in range(ys + 1):
                x, y = x0 + i * h, y0 + j * h
                if not point_in_poly(x, y, poly):
                    continue
                d = dist_to_boundary(x, y, poly)
                # prefer near-centroid points among (almost) equally deep ones: stable, natural anchors
                if d > best_d + 0.25 or (abs(d - best_d) <= 0.25 and
                                         math.hypot(x - c[0], y - c[1]) < math.hypot(best[0] - c[0], best[1] - c[1])):
                    best, best_d = (x, y), d
        x0, x1, y0, y1 = best[0] - h, best[0] + h, best[1] - h, best[1] + h
        h /= 4.0
    return best


def ray_exit(poly: Sequence[Pt], ox: float, oy: float, ux: float, uy: float) -> float:
    """Largest t >= 0 at which the ray o + t*u crosses the polygon boundary (0 if it never does)."""
    best = 0.0
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i][0], poly[i][1]
        bx, by = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        ex, ey = bx - ax, by - ay
        den = ux * ey - uy * ex
        if abs(den) < 1e-12:
            continue
        t = ((ax - ox) * ey - (ay - oy) * ex) / den
        s = ((ax - ox) * uy - (ay - oy) * ux) / den
        if t >= 0 and 0 <= s <= 1:
            best = max(best, t)
    return best


def clip_poly_rect(poly: Sequence[Pt], x0: float, x1: float, y0: float, y1: float) -> list[list[float]]:
    """Sutherland-Hodgman clip to an axis-aligned rectangle."""
    def clip(pts, inside, inter):
        out = []
        n = len(pts)
        for i in range(n):
            cur, prev = pts[i], pts[i - 1]
            ci, pi = inside(cur), inside(prev)
            if ci:
                if not pi:
                    out.append(inter(prev, cur))
                out.append(cur)
            elif pi:
                out.append(inter(prev, cur))
        return out

    def ix(xc):
        return lambda p, q: [xc, p[1] + (q[1] - p[1]) * (xc - p[0]) / (q[0] - p[0])]

    def iy(yc):
        return lambda p, q: [p[0] + (q[0] - p[0]) * (yc - p[1]) / (q[1] - p[1]), yc]

    pts = [list(p) for p in poly]
    for inside, inter in ((lambda p: p[0] >= x0, ix(x0)), (lambda p: p[0] <= x1, ix(x1)),
                          (lambda p: p[1] >= y0, iy(y0)), (lambda p: p[1] <= y1, iy(y1))):
        if not pts:
            break
        pts = clip(pts, inside, inter)
    return normalize(pts) if len(pts) >= 3 else []


def clip_line_rect(line: Sequence[Pt], x0: float, x1: float, y0: float, y1: float) -> list[list[list[float]]]:
    """Clip a polyline to a rectangle (Liang-Barsky per segment); returns the pieces inside."""
    pieces: list[list[list[float]]] = []
    cur: list[list[float]] = []
    for a, b in zip(line, line[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        t0, t1 = 0.0, 1.0
        ok = True
        for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
            if abs(p) < 1e-12:
                if q < 0:
                    ok = False
                    break
                continue
            r = q / p
            if p < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                ok = False
                break
        if not ok:
            if len(cur) > 1:
                pieces.append(cur)
            cur = []
            continue
        pa = [a[0] + t0 * dx, a[1] + t0 * dy]
        pb = [a[0] + t1 * dx, a[1] + t1 * dy]
        if cur and abs(cur[-1][0] - pa[0]) < 1e-6 and abs(cur[-1][1] - pa[1]) < 1e-6:
            cur.append(pb)
        else:
            if len(cur) > 1:
                pieces.append(cur)
            cur = [pa, pb]
        if t1 < 1.0:
            pieces.append(cur)
            cur = []
    if len(cur) > 1:
        pieces.append(cur)
    return pieces


def simplify(pts: Sequence[Pt], tol: float, closed: bool = True) -> list[list[float]]:
    """Douglas-Peucker. Closed rings keep at least 3 vertices."""
    pts = [list(p) for p in pts]
    if len(pts) < 4:
        return pts
    if closed:
        # split the ring at the vertex farthest from vertex 0
        far = max(range(len(pts)), key=lambda i: math.hypot(pts[i][0] - pts[0][0], pts[i][1] - pts[0][1]))
        a = _dp(pts[: far + 1], tol)
        b = _dp(pts[far:] + [pts[0]], tol)
        out = a[:-1] + b[:-1]
        return out if len(out) >= 3 else pts
    return _dp(pts, tol)


def _dp(pts: list[list[float]], tol: float) -> list[list[float]]:
    if len(pts) < 3:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        best, idx = -1.0, -1
        for k in range(i + 1, j):
            d = dist_point_seg(pts[k][0], pts[k][1], pts[i][0], pts[i][1], pts[j][0], pts[j][1])
            if d > best:
                best, idx = d, k
        if idx >= 0 and best > tol:
            keep[idx] = True
            stack.append((i, idx))
            stack.append((idx, j))
    return [p for p, k in zip(pts, keep) if k]


def rounded(poly: Iterable[Pt], nd: int = 2) -> list[list[float]]:
    return [[round(p[0], nd), round(p[1], nd)] for p in poly]
