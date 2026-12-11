"""Per-round randomisation of a scene (protocol v3 anti-memorisation).

A real district is a public map, so memorising it is harmless; what must not pay off is memorising
(instruction -> answer) pairs. Every round therefore gets:

  * a random rigid transform of the district: crop window (half-size 165..200 m) at a random offset,
    random rotation (any angle) and an optional mirror. "North" in instructions is always +y of the
    frame the miner receives, so relations are re-computed after the transform;
  * buildings cut by the window border stay as obstacles but become anonymous ("building", `edge`),
    so a cropped hotel can never be a target or an anchor;
  * shuffled landmark ids;
  * a random take-off point, random no-fly zones (`make_no_fly`) and a random wind (`make_wind`).

The transform is returned as a dict so that viewers can place the district's render layers (roads,
water...) in the round frame: q = R(theta) * M * (p - offset), M = diag(-1, 1) when mirrored.
"""

from __future__ import annotations

import math
import random
from typing import Any

from planner import geom
from planner.world import Landmark, Scene

WINDOW_HALF = (165.0, 200.0)
MIN_EDGE_AREA = 6.0  # m^2: smaller slivers of cut buildings are dropped


def xf_point(xf: dict[str, Any], x: float, y: float) -> tuple[float, float]:
    x, y = x - xf["offset"][0], y - xf["offset"][1]
    if xf["mirror"]:
        x = -x
    c, s = math.cos(xf["theta"]), math.sin(xf["theta"])
    return c * x - s * y, s * x + c * y


def _xf_poly(xf: dict[str, Any], poly: list[list[float]]) -> list[list[float]]:
    return geom.normalize([list(xf_point(xf, p[0], p[1])) for p in poly])


def _box_poly(lm: Landmark) -> list[list[float]]:
    x0, x1, y0, y1, _ = lm.box()
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def random_transform(base_half: float, rng: random.Random) -> dict[str, Any]:
    """Crop window that stays inside the district's inscribed circle for any rotation."""
    h = rng.uniform(*WINDOW_HALF)
    r_off = max(0.0, base_half - h * math.sqrt(2.0) - 4.0)
    a, r = rng.uniform(0, 2 * math.pi), r_off * math.sqrt(rng.random())
    return {"half": round(h, 1), "theta": round(rng.uniform(0, 2 * math.pi), 4), "mirror": rng.random() < 0.5,
            "offset": [round(r * math.cos(a), 1), round(r * math.sin(a), 1)]}


def transform_scene(base: Scene, xf: dict[str, Any], rng: random.Random) -> Scene:
    """Apply `xf` to a district scene, crop to the window, anonymise cut buildings, shuffle ids."""
    h = float(xf["half"])
    out: list[Landmark] = []
    for lm in base.landmarks:
        poly = _xf_poly(xf, lm.poly or _box_poly(lm))
        if len(poly) < 3:
            continue
        x0, x1, y0, y1 = geom.bbox(poly)
        inside = x0 >= -h and x1 <= h and y0 >= -h and y1 <= h
        if not inside and (x1 < -h or x0 > h or y1 < -h or y0 > h):
            continue
        edge = None
        kind, color, name, osm = lm.kind, lm.color, lm.name, lm.osm
        if not inside:
            if not lm.obstacle:
                continue  # parks / squares cut by the border are dropped (ambiguous "centre")
            poly = geom.normalize(geom.clip_poly_rect(poly, -h, h, -h, h))
            if len(poly) < 3 or abs(geom.area(poly)) < MIN_EDGE_AREA:
                continue
            x0, x1, y0, y1 = geom.bbox(poly)
            edge, kind, color, name = True, "building", None, None
        if lm.anchor and not edge:
            ax, ay = xf_point(xf, lm.anchor[0], lm.anchor[1])
        else:
            ax, ay = geom.interior_point(poly)
        out.append(Landmark(id="", kind=kind, color=color, cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, sx=x1 - x0,
                            sy=y1 - y0, height=lm.height, obstacle=lm.obstacle, poly=poly, anchor=[ax, ay],
                            name=name, osm=osm, edge=edge))
    shuffle_ids(out, rng)
    return Scene(seed=base.seed, landmarks=out, start=base.start, area_half=h, source="osm",
                 attribution=base.attribution)


def shuffle_ids(landmarks: list[Landmark], rng: random.Random) -> None:
    """Random, round-specific ids: B### for buildings, L## for open lots; list order sorted by id."""
    nb = sum(1 for lm in landmarks if lm.obstacle)
    no = len(landmarks) - nb
    bids = rng.sample(range(1, max(nb * 3, 10) + 1), nb)
    oids = rng.sample(range(1, max(no * 3, 10) + 1), no)
    for lm in landmarks:
        lm.id = f"B{bids.pop():03d}" if lm.obstacle else f"L{oids.pop():02d}"
    landmarks.sort(key=lambda lm: lm.id)


# ------------------------------------------------------------------ take-off point
def random_start(scene: Scene, goal: tuple[float, float, float], rng: random.Random,
                 min_goal_dist: float | None = None) -> tuple[float, float, float] | None:
    """A free spot on the ground: >= 8 m from every footprint, >= min_goal_dist from the goal."""
    h = scene.area_half
    need = min_goal_dist if min_goal_dist is not None else 0.75 * h
    for _ in range(400):
        x, y = rng.uniform(-h + 12, h - 12), rng.uniform(-h + 12, h - 12)
        if math.hypot(x - goal[0], y - goal[1]) < need:
            continue
        if all(lm.dist_xy(x, y) >= 8.0 for lm in scene.buildings
               if abs(lm.cx - x) < lm.sx / 2 + 10 and abs(lm.cy - y) < lm.sy / 2 + 10):
            return (round(x, 1), round(y, 1), 1.0)
    return None


# ------------------------------------------------------------------ no-fly zones
def nfz_contains(z: dict[str, Any], x: float, y: float, margin: float = 0.0) -> bool:
    if z["shape"] == "circle":
        return math.hypot(x - z["center"][0], y - z["center"][1]) <= z["radius"] + margin
    if margin <= 0:
        return geom.point_in_poly(x, y, z["poly"])
    return geom.dist_point_poly(x, y, z["poly"]) <= margin


def nfz_dist(z: dict[str, Any], x: float, y: float) -> float:
    """Horizontal distance to the zone (0 inside)."""
    if z["shape"] == "circle":
        return max(0.0, math.hypot(x - z["center"][0], y - z["center"][1]) - z["radius"])
    return geom.dist_point_poly(x, y, z["poly"])


def nfz_bbox(z: dict[str, Any]) -> tuple[float, float, float, float]:
    if z["shape"] == "circle":
        (cx, cy), r = z["center"], z["radius"]
        return cx - r, cy - r, cx + r, cy + r
    x0, x1, y0, y1 = geom.bbox(z["poly"])
    return x0, y0, x1, y1


def make_no_fly(start: tuple[float, float, float], goal: tuple[float, float, float], half: float,
                rng: random.Random, n: int) -> list[dict[str, Any]]:
    """n zones (circles or rotated rectangles, ground to unlimited altitude). Most sit across the direct
    start -> goal line, so ignoring them is costly; none covers the start or the goal (15 m margin)."""
    zones: list[dict[str, Any]] = []
    sx, sy, gx, gy = start[0], start[1], goal[0], goal[1]
    L = math.hypot(gx - sx, gy - sy) or 1.0
    ux, uy = (gx - sx) / L, (gy - sy) / L
    for k in range(n * 20):
        if len(zones) >= n:
            break
        on_line = k % 3 != 2 or not zones
        if on_line:
            f = rng.uniform(0.3, 0.7)
            off = rng.uniform(-25, 25)
            cx, cy = sx + ux * L * f - uy * off, sy + uy * L * f + ux * off
        else:
            cx, cy = rng.uniform(-half + 20, half - 20), rng.uniform(-half + 20, half - 20)
        zid = f"NFZ{len(zones) + 1}"
        if rng.random() < 0.5:
            r = rng.uniform(22, min(55, L * 0.3))
            z = {"id": zid, "shape": "circle", "center": [round(cx, 1), round(cy, 1)], "radius": round(r, 1)}
        else:
            w, l, a = rng.uniform(25, 60), rng.uniform(50, min(140, L * 0.7)), rng.uniform(0, math.pi)
            c, s = math.cos(a), math.sin(a)
            pts = [[cx + c * px - s * py, cy + s * px + c * py] for px, py in
                   ((-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2))]
            z = {"id": zid, "shape": "polygon", "poly": geom.normalize(geom.rounded(pts, 1))}
        if nfz_dist(z, sx, sy) < 15 or nfz_dist(z, gx, gy) < 15:
            continue
        x0, y0, x1, y1 = nfz_bbox(z)  # (x0, y0, x1, y1)
        if x1 < -half or x0 > half or y1 < -half or y0 > half:
            continue
        if any(_zones_overlap(z, o) for o in zones):
            continue
        zones.append(z)
    for z in zones:
        z["floor_m"], z["ceiling_m"] = 0, None  # no flight at any altitude
    return zones


def _zones_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ax0, ay0, ax1, ay1 = nfz_bbox(a)
    bx0, by0, bx1, by1 = nfz_bbox(b)
    return not (ax1 + 8 < bx0 or bx1 + 8 < ax0 or ay1 + 8 < by0 or by1 + 8 < ay0)


# ------------------------------------------------------------------ wind
def make_wind(rng: random.Random) -> dict[str, Any]:
    """Steady wind at 10 m (vector, m/s, the direction it blows TO), stronger with height (log profile),
    plus gusts. The simulator caps the drone's airspeed, so a headwind slows it down."""
    speed = rng.choice([0.0, 2.0, 3.0, 4.0, 5.0, 6.0]) if rng.random() < 0.85 else 0.0
    a = rng.uniform(0, 2 * math.pi)
    vec = [round(speed * math.cos(a), 2) + 0.0, round(speed * math.sin(a), 2) + 0.0] if speed else [0.0, 0.0]
    return {"vector_10m": vec,
            "profile": "log", "z0_m": 0.5, "max_factor": 1.4, "gust_sigma": round(0.15 + 0.04 * speed, 3)}


def wind_at(wind: dict[str, Any] | None, z: float) -> tuple[float, float]:
    if not wind:
        return 0.0, 0.0
    wx, wy = wind.get("vector_10m", (0.0, 0.0))
    z0 = float(wind.get("z0_m", 0.5))
    f = math.log(max(z, z0 + 0.5) / z0) / math.log(10.0 / z0)
    f = max(0.25, min(float(wind.get("max_factor", 1.4)), f))
    return wx * f, wy * f
