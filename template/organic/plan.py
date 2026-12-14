"""Macro-move plans of protocol drone-nav-v1-macro: schema, normalisation, pose prediction, hard safety rules.

A miner answers one organic step with ONE plan (JSON in ``DroneMacroSynapse.plan_json``):

    {"motion_kind": "world_delta", "forward_m": 25, "right_m": 0, "up_m": 5, "yaw_deg": 0,
     "confidence": 0.8, "explain": "..."}
    {"motion_kind": "discrete", "actions": [2, 2, 1, 1, 8], "confidence": 0.7, "explain": "..."}
    {"motion_kind": "exit", "confidence": 0.9, "explain": "on top of the red tower"}
    {"motion_kind": "send_to_user", "user_message": "I count 3 cranes", "explain": "..."}

Mission mode (konnex/051, multi-step missions with a checklist and a photo report) adds:
    {"motion_kind": "orbit", "center_forward_m": 60, "center_right_m": 0, "center_up_m": -40, "angle_deg": 90, ...}
    {"motion_kind": "look_at", "target_forward_m": 80, "target_right_m": -20, "target_up_m": -30, ...}
    {"motion_kind": "photo", "caption": "north facade of the green-dome building", ...}
    {"motion_kind": "report", "report_text": "all four sides photographed, back at the start", ...}

world_delta is in the drone body frame at the START of the move: forward along the heading, right = starboard, up = world
+Z, yaw_deg positive = turn LEFT (counter-clockwise seen from above). The drone translates and turns at the same time and
ends facing the new heading. Discrete ids keep the drone-nav-v1 vocabulary (``ACTION_LABELS_DRONE_NAV``); a sequence is
flown id by id without a new frame in between.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any

from template.openfly_policy_io import ACTION_LABELS_DRONE_NAV

PROTOCOL = "drone-nav-v1-macro"


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# Discrete step sizes (OpenFly eval vocabulary): metres / degrees per id.
DISCRETE_STEP: dict[int, tuple[float, float, float, float]] = {
    # id: (forward_m, right_m, up_m, yaw_deg)
    1: (3.0, 0.0, 0.0, 0.0),
    2: (0.0, 0.0, 0.0, 30.0),
    3: (0.0, 0.0, 0.0, -30.0),
    4: (0.0, 0.0, 3.0, 0.0),
    5: (0.0, 0.0, -3.0, 0.0),
    6: (0.0, -3.0, 0.0, 0.0),
    7: (0.0, 3.0, 0.0, 0.0),
    8: (6.0, 0.0, 0.0, 0.0),
    9: (9.0, 0.0, 0.0, 0.0),
}
MOTION_IDS = tuple(DISCRETE_STEP)
PHOTO_ID = 10
MAX_ACTIONS = int(_f("ORGANIC_MAX_ACTIONS", 16))
# per-plan clamps (also told to the miners in limits_json)
MAX_FORWARD_M = _f("ORGANIC_MAX_FORWARD_M", 60.0)
MAX_SIDE_M = _f("ORGANIC_MAX_SIDE_M", 40.0)
MAX_UP_M = _f("ORGANIC_MAX_UP_M", 30.0)
MAX_YAW_DEG = 180.0
# orbit (konnex/051): radius = distance drone -> centre, flown as an arc that keeps the camera on the centre
MIN_ORBIT_R = _f("ORGANIC_MIN_ORBIT_R_M", 8.0)
MAX_ORBIT_R = _f("ORGANIC_MAX_ORBIT_R_M", 250.0)
MAX_ORBIT_DEG = _f("ORGANIC_MAX_ORBIT_DEG", 180.0)
ORBIT_STEP_DEG = 15.0  # one waypoint per 15 degrees of arc
MISSION_ONLY_KINDS = ("photo", "report", "shoot", "return_start")
SIDES = ("north", "east", "south", "west")  # compass, north = the heading at the start of the mission
SIDE_ALIASES = {"n": "north", "e": "east", "s": "south", "w": "west"}
MOTION_KINDS = ("world_delta", "discrete", "orbit", "look_at")


def default_limits() -> dict[str, Any]:
    return {
        "max_forward_m": MAX_FORWARD_M, "max_side_m": MAX_SIDE_M, "max_up_m": MAX_UP_M, "max_yaw_deg": MAX_YAW_DEG,
        "max_actions": MAX_ACTIONS, "min_orbit_r_m": MIN_ORBIT_R, "max_orbit_r_m": MAX_ORBIT_R,
        "max_orbit_deg": MAX_ORBIT_DEG,
        # flight envelope; the orchestrator overrides with the real map (pose units: metres, z = altitude)
        "min_z": _f("ORGANIC_MIN_Z", 6.0), "max_z": _f("ORGANIC_MAX_Z", 250.0),
        "max_radius_m": _f("ORGANIC_MAX_RADIUS_M", 900.0), "origin_xy": [0.0, 0.0],
    }


@dataclass
class Plan:
    kind: str  # world_delta | discrete | exit | send_to_user | hover
    forward_m: float = 0.0
    right_m: float = 0.0
    up_m: float = 0.0
    yaw_deg: float = 0.0
    actions: list[int] = field(default_factory=list)
    user_message: str = ""
    photo: bool = False
    center_forward_m: float = 0.0  # orbit: centre / look_at: target, body frame at the start of the move
    center_right_m: float = 0.0
    center_up_m: float = 0.0  # height of the centre / target relative to the drone (negative = below): the camera tilts to it
    px: tuple[float, float, float] | None = None  # (u, v, dist_m): target given as a point in the current frame (resolved with the pose)
    angle_deg: float = 0.0  # orbit: + = counter-clockwise seen from above (the drone slides to its right)
    caption: str = ""  # photo
    side: str = ""  # shoot: compass side of the target to photograph
    report_text: str = ""  # report
    confidence: float = 0.5
    explain: str = ""
    notes: list[str] = field(default_factory=list)  # clamps applied etc.

    @property
    def terminal(self) -> bool:
        return self.kind in ("exit", "send_to_user", "report")

    def summary(self) -> str:
        s = self._summary()
        return s + (f"; then photo: {self.caption[:80]}" if self.caption and self.kind in MOTION_KINDS else "")

    def _summary(self) -> str:
        if self.kind == "world_delta":
            parts = []
            if abs(self.forward_m) >= 0.05:
                parts.append(f"{'forward' if self.forward_m > 0 else 'back'} {abs(self.forward_m):.0f} m")
            if abs(self.right_m) >= 0.05:
                parts.append(f"{'right' if self.right_m > 0 else 'left'} {abs(self.right_m):.0f} m")
            if abs(self.up_m) >= 0.05:
                parts.append(f"{'up' if self.up_m > 0 else 'down'} {abs(self.up_m):.0f} m")
            if abs(self.yaw_deg) >= 0.5:
                parts.append(f"turn {'left' if self.yaw_deg > 0 else 'right'} {abs(self.yaw_deg):.0f}°")
            return ", ".join(parts) or "hover"
        if self.kind == "discrete":
            return " ".join(ACTION_LABELS_DRONE_NAV.get(a, str(a)) for a in self.actions) or "hover"
        if self.px is not None and self.kind in ("orbit", "look_at"):
            return (f"{'orbit ' + format(abs(self.angle_deg), '.0f') + '° ' + ('counter-clockwise' if self.angle_deg > 0 else 'clockwise') if self.kind == 'orbit' else 'look at'}"
                    f" the target at ({self.px[0]:.2f}, {self.px[1]:.2f}) of the frame, {self.px[2]:.0f} m away")
        if self.kind == "orbit":
            r = math.hypot(self.center_forward_m, self.center_right_m)
            s = f"orbit {abs(self.angle_deg):.0f}° {'counter-clockwise' if self.angle_deg > 0 else 'clockwise'} at r={r:.0f} m"
            if abs(self.center_up_m) >= 1:
                s += f", centre {abs(self.center_up_m):.0f} m {'above' if self.center_up_m > 0 else 'below'}"
            return s + (f", {'up' if self.up_m > 0 else 'down'} {abs(self.up_m):.0f} m" if abs(self.up_m) >= 0.5 else "")
        if self.kind == "look_at":
            return f"look at the point {self.center_forward_m:.0f} m ahead, {abs(self.center_right_m):.0f} m " \
                   f"{'right' if self.center_right_m > 0 else 'left'}"
        if self.kind == "shoot":
            return f"shoot the {self.side} side of the target: " + (self.caption[:90] or "(no caption)")
        if self.kind == "return_start":
            return "return to the start point"
        if self.kind == "photo":
            return "photo: " + (self.caption[:100] or "(no caption)")
        if self.kind == "report":
            return "report: " + self.report_text[:100]
        if self.kind == "send_to_user":
            return "message: " + self.user_message[:120]
        return self.kind

    def to_dict(self) -> dict[str, Any]:
        d = {"motion_kind": self.kind, "confidence": round(self.confidence, 3), "explain": self.explain[:400],
             "summary": self.summary()}
        if self.kind == "world_delta":
            d.update(forward_m=round(self.forward_m, 2), right_m=round(self.right_m, 2), up_m=round(self.up_m, 2),
                     yaw_deg=round(self.yaw_deg, 1))
        if self.kind == "discrete":
            d["actions"] = list(self.actions)
        if self.px is not None:
            d.update(target_u=self.px[0], target_v=self.px[1], target_dist_m=self.px[2])
            if self.kind == "orbit":
                d.update(angle_deg=round(self.angle_deg, 1), up_m=round(self.up_m, 2))
        elif self.kind == "orbit":
            d.update(center_forward_m=round(self.center_forward_m, 2), center_right_m=round(self.center_right_m, 2),
                     center_up_m=round(self.center_up_m, 1), angle_deg=round(self.angle_deg, 1), up_m=round(self.up_m, 2))
        if self.kind == "look_at" and self.px is None:
            d.update(target_forward_m=round(self.center_forward_m, 2), target_right_m=round(self.center_right_m, 2),
                     target_up_m=round(self.center_up_m, 1))
        if self.kind == "shoot":
            d.update(side=self.side, caption=self.caption[:200])
            if self.px is not None:
                d.update(target_u=self.px[0], target_v=self.px[1], target_dist_m=self.px[2])
            else:
                d.update(center_forward_m=round(self.center_forward_m, 2), center_right_m=round(self.center_right_m, 2), center_up_m=round(self.center_up_m, 1))
        if self.kind == "photo":
            d["caption"] = self.caption[:200]
        elif self.caption and self.kind in MOTION_KINDS:
            d["photo_caption"] = self.caption[:200]
        if self.kind == "report":
            d["report_text"] = self.report_text[:1500]
        if self.user_message:
            d["user_message"] = self.user_message[:500]
        if self.photo:
            d["photo"] = True
        if self.notes:
            d["notes"] = list(self.notes)
        return d


def _num(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _clamp(v: float, lim: float, name: str, notes: list[str]) -> float:
    if abs(v) > lim:
        notes.append(f"{name} clamped {v:.0f}->{math.copysign(lim, v):.0f}")
        return math.copysign(lim, v)
    return v


def parse_plan(raw: Any, limits: dict[str, Any] | None = None) -> Plan:
    """Parse + normalise a miner answer; a motion may carry ``photo_caption`` (a photo right after it, mission mode)."""
    plan = _parse_plan(raw, limits)
    if plan.kind in MOTION_KINDS:
        obj = raw if isinstance(raw, dict) else _loose_json(raw)
        cap = " ".join(str((obj or {}).get("photo_caption") or "").split())[:200]
        if cap:
            plan.caption = cap
    return plan


def _loose_json(raw: Any) -> dict[str, Any] | None:
    try:
        s = str(raw)
        return json.loads(s[s.find("{"):s.rfind("}") + 1])
    except ValueError:
        return None


def _parse_plan(raw: Any, limits: dict[str, Any] | None = None) -> Plan:
    """Parse + normalise a miner answer (dict or JSON string). Raises ValueError when it is not a usable plan."""
    lim = {**default_limits(), **(limits or {})}
    obj = raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("```"):
            s = s.strip("`")
            s = s[s.find("{"):] if "{" in s else s
        a, b = s.find("{"), s.rfind("}")
        if a < 0:
            raise ValueError("no JSON object")
        obj = None
        if b > a:
            try:
                obj = json.loads(s[a:b + 1])
            except ValueError:
                obj = None
        if obj is None:  # answer cut by max_tokens inside "explain": close the string / object and try again
            for tail in ('"}', "}", '"}}', "}}"):
                try:
                    obj = json.loads(s[a:] + tail)
                    break
                except ValueError:
                    continue
        if obj is None:
            raise ValueError("no complete JSON object")
    if not isinstance(obj, dict):
        raise ValueError("plan is not an object")
    kind = str(obj.get("motion_kind") or obj.get("kind") or "").strip().lower()
    aliases = {"move": "world_delta", "delta": "world_delta", "actions": "discrete", "sequence": "discrete",
               "stop": "exit", "done": "exit", "message": "send_to_user", "circle": "orbit", "fly_around": "orbit",
               "take_photo": "photo", "make_photo": "photo", "snapshot": "photo", "final_report": "report",
               "finish": "report", "face": "look_at", "lookat": "look_at"}
    kind = aliases.get(kind, kind)
    conf = max(0.0, min(1.0, _num(obj.get("confidence"), 0.5)))
    explain = str(obj.get("explain") or obj.get("reason") or "").strip()[:600]
    notes: list[str] = []
    # legacy single action_id answers (drone-nav-v1)
    if not kind and obj.get("action_id") is not None:
        aid = int(_num(obj.get("action_id"), -1))
        kind = {0: "exit", 13: "exit", 12: "send_to_user"}.get(aid, "discrete")
        if kind == "discrete":
            obj = {**obj, "actions": [aid]}
    if kind == "world_delta":
        p = Plan("world_delta", confidence=conf, explain=explain, notes=notes)
        p.forward_m = _clamp(_num(obj.get("forward_m")), float(lim["max_forward_m"]), "forward_m", notes)
        p.right_m = _clamp(_num(obj.get("right_m")), float(lim["max_side_m"]), "right_m", notes)
        p.up_m = _clamp(_num(obj.get("up_m")), float(lim["max_up_m"]), "up_m", notes)
        yaw = _num(obj.get("yaw_deg"))
        if obj.get("yaw_deg") is None and obj.get("world_dyaw_rad") is not None:
            yaw = math.degrees(_num(obj.get("world_dyaw_rad")))
        yaw = (yaw + 180.0) % 360.0 - 180.0 if abs(yaw) > 180.0 else yaw
        p.yaw_deg = yaw
        p.photo = bool(obj.get("photo") or obj.get("make_photo"))
        if abs(p.forward_m) + abs(p.right_m) + abs(p.up_m) < 0.05 and abs(p.yaw_deg) < 0.5:
            raise ValueError("world_delta with no motion (use exit to stop)")
        return p
    if kind == "discrete":
        acts_raw = obj.get("actions")
        if acts_raw is None and obj.get("action_id") is not None:
            acts_raw = [obj.get("action_id")]
        if not isinstance(acts_raw, list) or not acts_raw:
            raise ValueError("discrete plan without actions")
        acts: list[int] = []
        photo = False
        for a in acts_raw:
            aid = int(_num(a, -1))
            if aid == PHOTO_ID:
                photo = True
                continue
            if aid not in MOTION_IDS:
                raise ValueError(f"action id {a!r} is not a motion id {list(MOTION_IDS)}")
            acts.append(aid)
        max_n = int(lim.get("max_actions") or MAX_ACTIONS)
        if len(acts) > max_n:
            notes.append(f"actions truncated {len(acts)}->{max_n}")
            acts = acts[:max_n]
        if not acts:
            raise ValueError("discrete plan has no motion")
        return Plan("discrete", actions=acts, photo=photo, confidence=conf, explain=explain, notes=notes)
    if kind == "return_start":
        return Plan("return_start", confidence=conf, explain=explain, notes=notes)
    if kind == "shoot":
        side = str(obj.get("side") or "").strip().lower()
        side = SIDE_ALIASES.get(side, side)
        if side not in SIDES:
            raise ValueError("shoot: side must be one of north, east, south, west")
        cap = " ".join(str(obj.get("caption") or obj.get("photo_caption") or "").split())[:200]
        if not cap:
            raise ValueError("shoot without caption")
        p = Plan("shoot", confidence=conf, explain=explain, notes=notes)
        p.side, p.caption = side, cap
        if obj.get("target_u") is not None and obj.get("target_v") is not None:
            u, v = _num(obj.get("target_u"), 0.5), _num(obj.get("target_v"), 0.5)
            dist = _num(obj.get("target_dist_m", obj.get("dist_m")), 0.0)
            if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
                raise ValueError("target_u / target_v are fractions of the frame, 0..1 (0,0 = top-left)")
            if dist < 3.0:
                raise ValueError("target_dist_m is required with target_u / target_v")
            p.px = (u, v, min(dist, 600.0))
        else:
            p.center_forward_m = _num(obj.get("center_forward_m"))
            p.center_right_m = _num(obj.get("center_right_m"))
            p.center_up_m = _clamp(_num(obj.get("center_up_m")), 300.0, "center_up_m", notes)
            if math.hypot(p.center_forward_m, p.center_right_m) < 1.0:
                raise ValueError("shoot: give the target as target_u/target_v/target_dist_m or center_forward_m/center_right_m")
        return p
    if kind in ("orbit", "look_at") and obj.get("target_u") is not None and obj.get("target_v") is not None:
        u, v = _num(obj.get("target_u"), 0.5), _num(obj.get("target_v"), 0.5)
        dist = _num(obj.get("target_dist_m", obj.get("dist_m")), 0.0)
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise ValueError("target_u / target_v are fractions of the frame, 0..1 (0,0 = top-left)")
        if dist < 3.0:
            raise ValueError("target_dist_m (straight-line distance to the target, metres) is required with target_u / target_v")
        p = Plan(kind, confidence=conf, explain=explain, notes=notes)
        p.px = (u, v, min(dist, 600.0))
        if kind == "orbit":
            p.angle_deg = _clamp(_num(obj.get("angle_deg"), 90.0), float(lim["max_orbit_deg"]), "angle_deg", notes)
            if abs(p.angle_deg) < 5.0:
                raise ValueError("orbit: angle_deg must be at least 5 degrees")
            p.up_m = _clamp(_num(obj.get("up_m")), float(lim["max_up_m"]), "up_m", notes)
        return p
    if kind == "orbit":
        cf = _num(obj.get("center_forward_m"))
        cr = _num(obj.get("center_right_m"))
        r = math.hypot(cf, cr)
        if r < 1e-6:
            raise ValueError("orbit: the centre must not be at the drone itself")
        if r < float(lim["min_orbit_r_m"]) or r > float(lim["max_orbit_r_m"]):
            tgt = min(max(r, float(lim["min_orbit_r_m"])), float(lim["max_orbit_r_m"]))
            notes.append(f"orbit radius clamped {r:.0f}->{tgt:.0f}")
            cf, cr = cf * tgt / r, cr * tgt / r
        ang = _clamp(_num(obj.get("angle_deg"), 90.0), float(lim["max_orbit_deg"]), "angle_deg", notes)
        if abs(ang) < 5.0:
            raise ValueError("orbit: angle_deg must be at least 5 degrees")
        p = Plan("orbit", confidence=conf, explain=explain, notes=notes)
        p.center_forward_m, p.center_right_m, p.angle_deg = cf, cr, ang
        p.center_up_m = _clamp(_num(obj.get("center_up_m")), 300.0, "center_up_m", notes)
        p.up_m = _clamp(_num(obj.get("up_m")), float(lim["max_up_m"]), "up_m", notes)
        return p
    if kind == "look_at":
        tf = _num(obj.get("target_forward_m", obj.get("center_forward_m")))
        tr = _num(obj.get("target_right_m", obj.get("center_right_m")))
        if math.hypot(tf, tr) < 1.0:
            raise ValueError("look_at: the target must be at least 1 m away")
        p = Plan("look_at", confidence=conf, explain=explain, notes=notes)
        p.center_forward_m, p.center_right_m = tf, tr
        p.center_up_m = _clamp(_num(obj.get("target_up_m", obj.get("center_up_m"))), 300.0, "target_up_m", notes)
        if abs(_look_yaw_deg(p)) < 1.0 and abs(p.center_up_m) < 2.0:
            raise ValueError("look_at: already facing the target (use another action)")
        return p
    if kind == "photo":
        cap = " ".join(str(obj.get("caption") or obj.get("label") or "").split())[:200]
        if not cap:
            raise ValueError("photo without caption")
        return Plan("photo", caption=cap, confidence=conf, explain=explain)
    if kind == "report":
        txt = " ".join(str(obj.get("report_text") or obj.get("user_message") or obj.get("message") or "").split())[:1500]
        if not txt:
            raise ValueError("report without report_text")
        return Plan("report", report_text=txt, confidence=conf, explain=explain)
    if kind == "exit":
        return Plan("exit", confidence=conf, explain=explain)
    if kind == "send_to_user":
        msg = str(obj.get("user_message") or obj.get("message") or "").strip()
        if not msg:
            raise ValueError("send_to_user without user_message")
        return Plan("send_to_user", user_message=msg[:800], confidence=conf, explain=explain)
    raise ValueError(f"unknown motion_kind {kind!r}")


# ------------------------------------------------------------------ geometry

def body_to_world(forward_m: float, right_m: float, yaw_rad: float) -> tuple[float, float]:
    """Body (forward, right) -> world (dx, dy) for the dashboard convention: forward = (cos, sin)(yaw), right = (sin, -cos)."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return forward_m * c + right_m * s, forward_m * s - right_m * c


HFOV_DEG = _f("ORGANIC_HFOV_DEG", 90.0)
ASPECT = _f("ORGANIC_ASPECT", 16 / 9)


def resolve_px(plan: Plan, pose: dict[str, Any] | None, limits: dict[str, Any] | None = None) -> Plan:
    """A target given as a point of the current frame (u, v, distance) -> body-frame centre / target of the plan.

    Camera: horizontal FOV HFOV_DEG, tilted by pose['pitch'] (degrees, negative = looking down). Ray through the pixel,
    scaled to the straight-line distance, expressed as forward / right / up of the drone body."""
    if plan.px is None:
        return plan
    lim = {**default_limits(), **(limits or {})}
    u, v, dist = plan.px
    pitch = math.radians(float((pose or {}).get("pitch") if (pose or {}).get("pitch") is not None else -6.0))
    tx = math.tan(math.radians(HFOV_DEG) / 2)
    ty = tx / ASPECT
    cx, cy = (u - 0.5) * 2 * tx, (0.5 - v) * 2 * ty  # right / up components of the ray in camera axes
    # camera axes in the body frame: forward (cos p, 0, sin p), up (-sin p, 0, cos p), right (0, 1, 0)
    fwd = math.cos(pitch) - cy * math.sin(pitch)
    up = math.sin(pitch) + cy * math.cos(pitch)
    n = math.sqrt(fwd * fwd + cx * cx + up * up)
    plan.center_forward_m, plan.center_right_m, plan.center_up_m = (dist * fwd / n, dist * cx / n, dist * up / n)
    plan.px = None
    if plan.kind == "orbit":
        r = math.hypot(plan.center_forward_m, plan.center_right_m)
        if r < float(lim["min_orbit_r_m"]) or r > float(lim["max_orbit_r_m"]):
            tgt = min(max(r, float(lim["min_orbit_r_m"])), float(lim["max_orbit_r_m"]))
            plan.notes.append(f"orbit radius clamped {r:.0f}->{tgt:.0f}")
            k = tgt / max(r, 1e-6)
            plan.center_forward_m, plan.center_right_m = plan.center_forward_m * k, plan.center_right_m * k
    elif plan.kind == "look_at" and math.hypot(plan.center_forward_m, plan.center_right_m) < 1.0:
        raise ValueError("look_at: the target must be at least 1 m away horizontally")
    return plan


def camera_pitch(horizontal_m: float, dz_m: float) -> float:
    """Camera tilt (degrees, negative = looking down) that puts a point dz_m above the drone, horizontal_m away, in the centre."""
    return max(-80.0, min(30.0, math.degrees(math.atan2(dz_m, max(horizontal_m, 1.0)))))


def _look_yaw_deg(plan: Plan) -> float:
    """look_at: how far to turn (degrees, + = left) so that the target in the body frame is straight ahead."""
    return math.degrees(math.atan2(-plan.center_right_m, plan.center_forward_m))


def orbit_waypoints(plan: Plan, pose: dict[str, float]) -> list[dict[str, float]]:
    """Arc around the centre (body frame at the start): one pose per ORBIT_STEP_DEG, camera always on the centre."""
    x, y, z, yaw = (float(pose.get(k, 0.0)) for k in ("x", "y", "z", "yaw"))
    dx, dy = body_to_world(plan.center_forward_m, plan.center_right_m, yaw)
    cx, cy = x + dx, y + dy
    r = math.hypot(dx, dy)
    a0 = math.atan2(y - cy, x - cx)
    n = max(1, math.ceil(abs(plan.angle_deg) / ORBIT_STEP_DEG))
    sign = 1.0 if plan.angle_deg > 0 else -1.0
    out = []
    for k in range(1, n + 1):
        a = a0 + sign * math.radians(abs(plan.angle_deg)) * k / n
        px, py = cx + r * math.cos(a), cy + r * math.sin(a)
        pz = z + plan.up_m * k / n
        out.append({"x": px, "y": py, "z": pz, "yaw": math.atan2(cy - py, cx - px),
                    "pitch": camera_pitch(r, z + plan.center_up_m - pz)})
    return out


def waypoints(plan: Plan, pose: dict[str, float]) -> list[dict[str, float]]:
    """Poses (x, y, z, yaw rad) the drone passes, start excluded. world_delta = one segment, discrete = one per id."""
    x, y, z, yaw = (float(pose.get(k, 0.0)) for k in ("x", "y", "z", "yaw"))
    out: list[dict[str, float]] = []
    if plan.kind == "world_delta":
        dx, dy = body_to_world(plan.forward_m, plan.right_m, yaw)
        out.append({"x": x + dx, "y": y + dy, "z": z + plan.up_m, "yaw": yaw + math.radians(plan.yaw_deg)})
    elif plan.kind == "orbit":
        out = orbit_waypoints(plan, pose)
    elif plan.kind == "look_at":
        out.append({"x": x, "y": y, "z": z, "yaw": yaw + math.radians(_look_yaw_deg(plan)),
                    "pitch": camera_pitch(math.hypot(plan.center_forward_m, plan.center_right_m), plan.center_up_m)})
    elif plan.kind == "discrete":
        for a in plan.actions:
            f, r, u, yd = DISCRETE_STEP[a]
            dx, dy = body_to_world(f, r, yaw)
            x, y, z, yaw = x + dx, y + dy, z + u, yaw + math.radians(yd)
            out.append({"x": x, "y": y, "z": z, "yaw": yaw})
    for w in out:
        w["yaw"] = (w["yaw"] + math.pi) % (2 * math.pi) - math.pi
    return out


def path_length(plan: Plan, pose: dict[str, float]) -> float:
    pts = [{k: float(pose.get(k, 0.0)) for k in ("x", "y", "z")}] + waypoints(plan, pose)
    return sum(math.dist((a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"])) for a, b in zip(pts, pts[1:]))


def hard_safety(plan: Plan, pose: dict[str, float] | None, limits: dict[str, Any] | None) -> list[str]:
    """Rule violations that reject a plan no matter what the judge says (ground, ceiling, leaving the map)."""
    if pose is None or plan.kind not in MOTION_KINDS:
        return []
    lim = {**default_limits(), **(limits or {})}
    bad: list[str] = []
    ox, oy = (lim.get("origin_xy") or [0.0, 0.0])[:2]
    for w in waypoints(plan, pose):
        if w["z"] < float(lim["min_z"]):
            bad.append(f"descends to z={w['z']:.0f} m, below the {float(lim['min_z']):.0f} m floor (ground)")
            break
        if w["z"] > float(lim["max_z"]):
            bad.append(f"climbs to z={w['z']:.0f} m, above the {float(lim['max_z']):.0f} m ceiling")
            break
        if math.hypot(w["x"] - float(ox), w["y"] - float(oy)) > float(lim["max_radius_m"]):
            bad.append(f"leaves the flight area ({float(lim['max_radius_m']):.0f} m from the start)")
            break
    return bad
