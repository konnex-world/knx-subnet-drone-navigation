"""Validator-side flight simulation and scoring (protocol v3).

Point-mass multirotor: the commanded waypoints are tracked by a cascaded position -> velocity
controller (the drone brakes so it can stop at each waypoint, like a PX4/ArduPilot waypoint follower)
with acceleration / speed limits (horizontal and vertical separately) and ground contact.

v3 additions (all deterministic for a given seed):
  * wind: steady vector with a logarithmic height profile + gusts. The drone's AIRSPEED is capped at
    V_H, so a headwind lowers the ground speed (flying low, where the wind is weaker, can be faster);
  * no-fly zones: every 0.05 s step inside a zone (drone radius included) counts as a violation;
  * clearance: the smallest horizontal distance to a building the drone passes beside (below its roof
    + 2 m), ignoring the last 12 m around the goal; used as a safety term in the score.

Buildings are solid prisms (boxes, or polygon footprints in OSM scenes); touching one is a crash.
Pure Python, no numpy: <= 240 s at 20 Hz; a 10 m spatial hash keeps the geometry tests cheap.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from planner import geom
from planner.augment import nfz_bbox, nfz_contains, wind_at
from planner.world import Scene

DT = 0.05
MAX_T = 240.0
V_H, V_UP, V_DOWN = 12.0, 5.0, 3.0  # m/s (V_H is the airspeed limit)
A_H, A_V = 5.0, 3.0  # m/s^2
KP, KV, BRAKE = 1.5, 2.5, 0.7  # position gain (1/s), velocity gain (1/s), share of accel used to brake
WP_TOL = 1.5
DRONE_R = 0.4
MAX_WAYPOINTS = 300
CEILING = 200.0  # m; raised to tallest building + 50 m in scenes with skyscrapers
CELL = 10.0  # spatial hash cell
CLEAR_PROBE = 8.0  # clearance is measured up to this distance
GOAL_IGNORE_R = 12.0  # clearance is not measured this close to the goal (roofs, facades are the goal)


def _obstacle_index(scene: Scene, grow: float) -> dict[tuple[int, int], list[tuple]]:
    """cell -> obstacles whose bounding box (grown by `grow`) touches it."""
    key = ("sim_index", CELL, grow)
    if key in scene.cache:
        return scene.cache[key]
    idx: dict[tuple[int, int], list[tuple]] = {}
    for lm in scene.buildings:
        x0, x1, y0, y1, h = lm.box()
        ob = (x0, x1, y0, y1, h, lm.poly)
        for i in range(math.floor((x0 - grow) / CELL), math.floor((x1 + grow) / CELL) + 1):
            for j in range(math.floor((y0 - grow) / CELL), math.floor((y1 + grow) / CELL) + 1):
                idx.setdefault((i, j), []).append(ob)
    scene.cache[key] = idx
    return idx


def _hits(idx: dict[tuple[int, int], list[tuple]], px: float, py: float, pz: float) -> bool:
    for (x0, x1, y0, y1, h, poly) in idx.get((math.floor(px / CELL), math.floor(py / CELL)), ()):
        if x0 - DRONE_R <= px <= x1 + DRONE_R and y0 - DRONE_R <= py <= y1 + DRONE_R and pz < h - 0.05:
            if poly is None or geom.dist_point_poly(px, py, poly) <= DRONE_R:
                return True
    return False


def _clearance(idx: dict[tuple[int, int], list[tuple]], px: float, py: float, pz: float) -> float:
    best = CLEAR_PROBE
    for (x0, x1, y0, y1, h, poly) in idx.get((math.floor(px / CELL), math.floor(py / CELL)), ()):
        if pz > h + 2.0:
            continue
        dx = max(x0 - px, 0.0, px - x1)
        dy = max(y0 - py, 0.0, py - y1)
        if dx >= best or dy >= best:
            continue
        d = geom.dist_point_poly(px, py, poly) if poly else math.hypot(dx, dy)
        best = min(best, d)
    return best


def _nfz_index(zones: list[dict[str, Any]]) -> dict[tuple[int, int], list[dict[str, Any]]]:
    idx: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for z in zones:
        x0, y0, x1, y1 = nfz_bbox(z)
        for i in range(math.floor((x0 - DRONE_R) / CELL), math.floor((x1 + DRONE_R) / CELL) + 1):
            for j in range(math.floor((y0 - DRONE_R) / CELL), math.floor((y1 + DRONE_R) / CELL) + 1):
                idx.setdefault((i, j), []).append(z)
    return idx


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
    nofly_s: float = 0.0
    nofly_zones: list[str] = field(default_factory=list)
    min_clearance: float = CLEAR_PROBE
    error: str | None = None
    track: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "final": [round(v, 2) for v in self.final], "dist_to_goal": round(self.dist_to_goal, 2),
            "reached": self.reached, "collision": self.collision, "time_s": round(self.time_s, 1),
            "path_len": round(self.path_len, 1), "waypoints": self.waypoints, "nofly_s": round(self.nofly_s, 2),
            "nofly_zones": self.nofly_zones, "min_clearance": round(self.min_clearance, 2), "error": self.error,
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
        radius: float, seed: int = 0, keep_track: bool = False, no_fly: list[dict[str, Any]] | None = None,
        wind: dict[str, Any] | None = None) -> FlightResult:
    rng = random.Random(seed)
    px, py, pz = scene.start
    vx = vy = vz = 0.0
    gx_ = gy_ = 0.0  # gust (m/s^2 disturbance)
    gust = float((wind or {}).get("gust_sigma", 0.15))
    idx = _obstacle_index(scene, DRONE_R)
    cidx = _obstacle_index(scene, CLEAR_PROBE)
    zidx = _nfz_index(no_fly or [])
    half = scene.area_half
    ceiling = max(CEILING, scene.max_height + 50.0)
    t = 0.0
    path = 0.0
    i = 0
    collision = None
    hold = 0.0
    nofly_steps = 0
    zones_hit: list[str] = []
    min_clear = CLEAR_PROBE
    step = 0
    track: list[list[float]] = []
    if keep_track:
        track.append([round(px, 2), round(py, 2), round(pz, 2)])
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
        gx_ += (rng.gauss(0, gust) - 0.2 * gx_) * DT * 5
        gy_ += (rng.gauss(0, gust) - 0.2 * gy_) * DT * 5
        vx, vy = vx + (ax + gx_) * DT, vy + (ay + gy_) * DT
        # airspeed cap: |v - w| <= V_H (a headwind lowers the reachable ground speed)
        wx, wy = wind_at(wind, pz)
        rx, ry = _clamp_norm2(vx - wx, vy - wy, V_H)
        vx, vy = _clamp_norm2(wx + rx, wy + ry, V_H + math.hypot(wx, wy))
        vz = max(-V_DOWN, min(V_UP, vz + az * DT))
        nx, ny, nz = px + vx * DT, py + vy * DT, pz + vz * DT
        path += math.sqrt((nx - px) ** 2 + (ny - py) ** 2 + (nz - pz) ** 2)
        px, py, pz = nx, ny, nz
        t += DT
        step += 1
        if keep_track and step % 10 == 0:
            track.append([round(px, 2), round(py, 2), round(pz, 2)])
        if pz < 0.0:
            pz, vz = 0.0, 0.0
        if _hits(idx, px, py, pz):
            collision = "building"
            break
        if abs(px) > half + 30 or abs(py) > half + 30 or pz > ceiling:
            collision = "out_of_bounds"
            break
        cell = (math.floor(px / CELL), math.floor(py / CELL))
        for z in zidx.get(cell, ()):
            if nfz_contains(z, px, py, DRONE_R):
                nofly_steps += 1
                if z["id"] not in zones_hit:
                    zones_hit.append(z["id"])
                break
        if step % 2 == 0 and pz > 0.3 and math.hypot(px - goal[0], py - goal[1]) > GOAL_IGNORE_R:
            min_clear = min(min_clear, _clearance(cidx, px, py, pz))
        # finished: at last waypoint and (almost) stopped for 1 s
        if i == len(waypoints) - 1:
            if math.sqrt(ex * ex + ey * ey + ez * ez) < 0.8 and math.sqrt(vx * vx + vy * vy + vz * vz) < 0.4:
                hold += DT
                if hold >= 1.0:
                    break
            else:
                hold = 0.0
    if keep_track and (not track or track[-1] != [round(px, 2), round(py, 2), round(pz, 2)]):
        track.append([round(px, 2), round(py, 2), round(pz, 2)])
    d = math.dist((px, py, pz), goal)
    return FlightResult(ok=True, final=(px, py, pz), dist_to_goal=d, reached=d <= radius and collision is None,
                        collision=collision, time_s=t, path_len=path, waypoints=len(waypoints),
                        nofly_s=nofly_steps * DT, nofly_zones=zones_hit, min_clearance=min_clear, track=track)


# ------------------------------------------------------------------ scoring
NOFLY_FACTOR = 0.1  # any intrusion into a no-fly zone keeps 10 % of the score
COLLISION_FACTOR = 0.2


def score_components(res: FlightResult, scene: Scene, goal: tuple[float, float, float], radius: float,
                     ref_time_s: float | None = None) -> dict[str, float]:
    """Score v3 in [0, 1] and its parts.

      proximity = exp(-max(0, d - radius) / 10)          d: final distance to the hidden goal
      quality   = 0.55 + 0.15 * efficiency + 0.20 * time + 0.10 * clearance
      score     = proximity * quality;  >= 0.6 when the goal is reached cleanly
      x 0.1 for any no-fly intrusion, x 0.2 for a crash / leaving the map

    efficiency = straight distance / flown distance; time = validator reference flight time / this
    flight time (capped at 1; 1 - t / 240 s when there is no reference); clearance = (min horizontal
    gap to buildings beside the path - 1 m) / 5 m, capped to [0, 1].
    """
    if not res.ok:
        return {"score": 0.0}
    straight = math.dist(scene.start, goal)
    proximity = math.exp(-max(0.0, res.dist_to_goal - radius) / 10.0)
    efficiency = min(1.0, straight / max(res.path_len, 1e-6)) if res.path_len > 0 else 0.0
    if ref_time_s and res.time_s > 0:
        time_c = min(1.0, ref_time_s / res.time_s)
    else:
        time_c = max(0.0, 1.0 - res.time_s / MAX_T)
    clear_c = max(0.0, min(1.0, (res.min_clearance - 1.0) / 5.0))
    s = proximity * (0.55 + 0.15 * efficiency + 0.20 * time_c + 0.10 * clear_c)
    if res.reached and not res.nofly_s:
        s = max(s, 0.6)
    if res.nofly_s > 0:
        s *= NOFLY_FACTOR
    if res.collision:
        s *= COLLISION_FACTOR
    return {"score": round(max(0.0, min(1.0, s)), 4), "proximity": round(proximity, 4),
            "efficiency": round(efficiency, 4), "time": round(time_c, 4), "clearance": round(clear_c, 4)}


def score_flight(res: FlightResult, scene: Scene, goal: tuple[float, float, float], radius: float,
                 ref_time_s: float | None = None) -> float:
    return score_components(res, scene, goal, radius, ref_time_s)["score"]
