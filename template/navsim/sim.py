"""Validator-side flight simulation and scoring.

Point-mass multirotor: the commanded waypoints are tracked by a cascaded position -> velocity
controller (the drone brakes so it can stop at each waypoint, like a PX4/ArduPilot waypoint
follower) with acceleration / speed limits (horizontal and vertical separately), first-order wind
gusts and ground contact. Buildings are solid prisms (boxes, or polygon footprints in OSM scenes);
touching one is a crash. Pure numpy-free Python (the loop is small: <= 240 s at 20 Hz); a 10 m
spatial hash keeps the collision test cheap with hundreds of real buildings.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from template.navsim import geom
from template.navsim.world import Scene

DT = 0.05
MAX_T = 240.0
V_H, V_UP, V_DOWN = 12.0, 5.0, 3.0  # m/s
A_H, A_V = 5.0, 3.0  # m/s^2
KP, KV, BRAKE = 1.5, 2.5, 0.7  # position gain (1/s), velocity gain (1/s), share of accel used to brake
WP_TOL = 1.5
DRONE_R = 0.4
MAX_WAYPOINTS = 300
CEILING = 200.0  # m; raised to tallest building + 50 m in scenes with skyscrapers
CELL = 10.0  # spatial hash cell for the collision test


def _obstacle_index(scene: Scene) -> dict[tuple[int, int], list[tuple]]:
    """cell -> obstacles touching it (bounding box grown by DRONE_R)."""
    key = ("sim_index", CELL)
    if key in scene.cache:
        return scene.cache[key]
    idx: dict[tuple[int, int], list[tuple]] = {}
    for lm in scene.buildings:
        x0, x1, y0, y1, h = lm.box()
        ob = (x0, x1, y0, y1, h, lm.poly)
        for i in range(math.floor((x0 - DRONE_R) / CELL), math.floor((x1 + DRONE_R) / CELL) + 1):
            for j in range(math.floor((y0 - DRONE_R) / CELL), math.floor((y1 + DRONE_R) / CELL) + 1):
                idx.setdefault((i, j), []).append(ob)
    scene.cache[key] = idx
    return idx


def _hits(idx: dict[tuple[int, int], list[tuple]], px: float, py: float, pz: float) -> bool:
    for (x0, x1, y0, y1, h, poly) in idx.get((math.floor(px / CELL), math.floor(py / CELL)), ()):
        if x0 - DRONE_R <= px <= x1 + DRONE_R and y0 - DRONE_R <= py <= y1 + DRONE_R and pz < h - 0.05:
            if poly is None or geom.dist_point_poly(px, py, poly) <= DRONE_R:
                return True
    return False


@dataclass
class FlightResult:
    ok: bool
    final: tuple[float, float, float]
    dist_to_goal: float
    reached: bool
    collision: str | None
    time_s: float
    path_len: float
    waypoints: int
    error: str | None = None
    track: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "final": [round(v, 2) for v in self.final], "dist_to_goal": round(self.dist_to_goal, 2),
            "reached": self.reached, "collision": self.collision, "time_s": round(self.time_s, 1),
            "path_len": round(self.path_len, 1), "waypoints": self.waypoints, "error": self.error,
        }


def _clamp_norm2(x: float, y: float, m: float) -> tuple[float, float]:
    n = math.hypot(x, y)
    if n > m > 0:
        return x * m / n, y * m / n
    return x, y


def parse_waypoints(raw: Any) -> list[tuple[float, float, float]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("waypoints must be a non-empty list")
    if len(raw) > MAX_WAYPOINTS:
        raise ValueError(f"too many waypoints ({len(raw)} > {MAX_WAYPOINTS})")
    out = []
    for p in raw:
        if not isinstance(p, (list, tuple)) or len(p) != 3:
            raise ValueError("waypoint must be [x, y, z]")
        x, y, z = (float(v) for v in p)
        if not all(math.isfinite(v) for v in (x, y, z)):
            raise ValueError("non-finite waypoint")
        out.append((x, y, z))
    return out


def fly(scene: Scene, waypoints: list[tuple[float, float, float]], goal: tuple[float, float, float],
        radius: float, seed: int = 0, keep_track: bool = False) -> FlightResult:
    rng = random.Random(seed)
    px, py, pz = scene.start
    vx = vy = vz = 0.0
    wx = wy = 0.0  # wind (m/s^2 disturbance)
    idx = _obstacle_index(scene)
    half = scene.area_half
    ceiling = max(CEILING, scene.max_height + 50.0)
    t = 0.0
    path = 0.0
    i = 0
    collision = None
    hold = 0.0
    track: list[list[float]] = []
    while t < MAX_T:
        tx, ty, tz = waypoints[min(i, len(waypoints) - 1)]
        ex, ey, ez = tx - px, ty - py, tz - pz
        if i < len(waypoints) - 1 and math.sqrt(ex * ex + ey * ey + ez * ez) < WP_TOL:
            i += 1
            continue
        # position -> velocity setpoint (braking profile), velocity -> acceleration with limits
        dh = math.hypot(ex, ey)
        sp = min(V_H, math.sqrt(2.0 * BRAKE * A_H * dh), KP * dh)
        vdx, vdy = (ex / dh * sp, ey / dh * sp) if dh > 1e-9 else (0.0, 0.0)
        vmax_z = V_UP if ez > 0 else V_DOWN
        vdz = math.copysign(min(vmax_z, math.sqrt(2.0 * BRAKE * A_V * abs(ez)), KP * abs(ez)), ez)
        ax, ay = _clamp_norm2(KV * (vdx - vx), KV * (vdy - vy), A_H)
        az = max(-A_V, min(A_V, KV * (vdz - vz)))
        wx += (rng.gauss(0, 0.15) - 0.2 * wx) * DT * 5
        wy += (rng.gauss(0, 0.15) - 0.2 * wy) * DT * 5
        vx, vy = _clamp_norm2(vx + (ax + wx) * DT, vy + (ay + wy) * DT, V_H)
        vz = max(-V_DOWN, min(V_UP, vz + az * DT))
        nx, ny, nz = px + vx * DT, py + vy * DT, pz + vz * DT
        path += math.sqrt((nx - px) ** 2 + (ny - py) ** 2 + (nz - pz) ** 2)
        px, py, pz = nx, ny, nz
        t += DT
        if keep_track and int(t / DT) % 10 == 0:
            track.append([round(px, 2), round(py, 2), round(pz, 2)])
        if pz < 0.0:
            pz, vz = 0.0, 0.0
        if _hits(idx, px, py, pz):
            collision = "building"
            break
        if abs(px) > half + 30 or abs(py) > half + 30 or pz > ceiling:
            collision = "out_of_bounds"
            break
        # finished: at last waypoint and (almost) stopped for 1 s
        if i == len(waypoints) - 1:
            if math.sqrt(ex * ex + ey * ey + ez * ez) < 0.8 and math.sqrt(vx * vx + vy * vy + vz * vz) < 0.4:
                hold += DT
                if hold >= 1.0:
                    break
            else:
                hold = 0.0
    d = math.dist((px, py, pz), goal)
    return FlightResult(ok=True, final=(px, py, pz), dist_to_goal=d, reached=d <= radius and collision is None,
                        collision=collision, time_s=t, path_len=path, waypoints=len(waypoints), track=track)


def score_flight(res: FlightResult, scene: Scene, goal: tuple[float, float, float], radius: float) -> float:
    """0..1. Everything is scaled by how close the drone ended to the hidden goal, so an answer that
    goes to the wrong place (or nowhere) earns ~0 however short and safe it is; within that,
    path efficiency and flight time decide. Collisions keep only 30 %."""
    if not res.ok:
        return 0.0
    straight = math.dist(scene.start, goal)
    proximity = math.exp(-max(0.0, res.dist_to_goal - radius) / 10.0)
    efficiency = min(1.0, straight / max(res.path_len, 1e-6)) if res.path_len > 0 else 0.0
    speed = max(0.0, 1.0 - res.time_s / MAX_T)
    s = proximity * (0.7 + 0.15 * efficiency + 0.15 * speed)
    if res.reached:
        s = max(s, 0.75)
    if res.collision:
        s *= 0.3
    return round(max(0.0, min(1.0, s)), 4)
