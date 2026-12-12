"""Macro-move plans of protocol drone-nav-v1-macro: schema, normalisation, pose prediction, hard safety rules.

A miner answers one organic step with ONE plan (JSON in ``DroneMacroSynapse.plan_json``):

    {"motion_kind": "world_delta", "forward_m": 25, "right_m": 0, "up_m": 5, "yaw_deg": 0,
     "confidence": 0.8, "explain": "..."}
    {"motion_kind": "discrete", "actions": [2, 2, 1, 1, 8], "confidence": 0.7, "explain": "..."}
    {"motion_kind": "exit", "confidence": 0.9, "explain": "on top of the red tower"}
    {"motion_kind": "send_to_user", "user_message": "I count 3 cranes", "explain": "..."}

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


def default_limits() -> dict[str, Any]:
    return {
        "max_forward_m": MAX_FORWARD_M, "max_side_m": MAX_SIDE_M, "max_up_m": MAX_UP_M, "max_yaw_deg": MAX_YAW_DEG,
        "max_actions": MAX_ACTIONS,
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
    confidence: float = 0.5
    explain: str = ""
    notes: list[str] = field(default_factory=list)  # clamps applied etc.

    @property
    def terminal(self) -> bool:
        return self.kind in ("exit", "send_to_user")

    def summary(self) -> str:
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
               "stop": "exit", "done": "exit", "message": "send_to_user"}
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


def waypoints(plan: Plan, pose: dict[str, float]) -> list[dict[str, float]]:
    """Poses (x, y, z, yaw rad) the drone passes, start excluded. world_delta = one segment, discrete = one per id."""
    x, y, z, yaw = (float(pose.get(k, 0.0)) for k in ("x", "y", "z", "yaw"))
    out: list[dict[str, float]] = []
    if plan.kind == "world_delta":
        dx, dy = body_to_world(plan.forward_m, plan.right_m, yaw)
        out.append({"x": x + dx, "y": y + dy, "z": z + plan.up_m, "yaw": yaw + math.radians(plan.yaw_deg)})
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
    if pose is None or plan.kind not in ("world_delta", "discrete"):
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
