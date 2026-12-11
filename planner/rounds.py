"""Validator side of protocol v3: build a round (scene + instruction + constraints + hidden truth).

    round = make_round(seed, pool)          # pool: {name: district dict} from planner.pool
    payload = round.public()                # what every miner receives (no target, no goal)
    ... miners answer {"target_id", "goal_type", "waypoints": [[x, y, z], ...]} ...
    result = score_answer(round, answer, idx)

A round is deterministic for (seed, pool). Scenes come from real OpenStreetMap districts (randomly
cropped / rotated / mirrored, see planner.augment) or, with probability PROCEDURAL_SHARE, from the
procedural generator of protocol v2. Every round adds a random take-off point, 0-3 no-fly zones and a
wind. The validator also plans and flies its own reference route (truth target, A* around no-fly
zones); a round whose reference cannot reach the goal cleanly is rejected and rebuilt, so every task is
solvable, and the reference flight time sets the "time" term of the score.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

from planner import PROTOCOL, augment
from planner.astar import plan
from planner.sim import FlightResult, fly, parse_waypoints, score_components
from planner.tasks import (DIRECTIONS, GENERIC_KINDS, GOAL_RADIUS, TEMPLATES, _goal_is_clear, _scene_descriptions,
                           _unique_descriptions, goal_for, render_description)
from planner.world import Scene, generate_scene

PROCEDURAL_SHARE = 0.2
NFZ_COUNTS = (0, 1, 1, 2, 2, 2, 3)

EXTRA_TEMPLATES = {
    "roof": ("Put the drone down on the roof of the {d}.", "Your destination is the rooftop of the {d}; land there."),
    "above": ("Hold a hover {n} m above the {d}.", "Fly to the {d} and wait {n} meters above it."),
    "side": ("Hold {a} m altitude off the {dir} facade of the {d}.",),
    "land": ("Bring the drone down in the centre of the {d}.",),
}
PREFIXES = ("", "", "", "Mission: ", "Drone task: ", "Next job: ")
NFZ_SUFFIX = ("Stay out of the no-fly zones.", "Avoid the restricted airspace.",
              "Do not enter any no-fly zone on the way.", "Keep clear of the no-fly areas.")
WIND_SUFFIX = ("Mind the wind.", "Expect wind on the way.")


@dataclass
class Round:
    round_id: str
    seed: int
    scene: Scene
    instruction: str
    target_id: str
    goal_type: str
    params: dict[str, Any]
    goal: tuple[float, float, float]
    radius: float
    no_fly: list[dict[str, Any]]
    wind: dict[str, Any]
    district: str | None  # None = procedural
    transform: dict[str, Any] | None
    reference: dict[str, Any] = field(default_factory=dict)
    created: float = field(default_factory=time.time)

    def public(self) -> dict[str, Any]:
        """The task as sent to miners: no target id, no goal, no district name."""
        return {
            "protocol": PROTOCOL,
            "task_id": self.round_id,
            "instruction": self.instruction,
            "scene": self.scene.to_dict(),
            "start": [round(v, 2) for v in self.scene.start],
            "constraints": {"no_fly": self.no_fly, "wind": self.wind, "limits": limits()},
        }

    def truth(self) -> dict[str, Any]:
        return {"target_id": self.target_id, "goal_type": self.goal_type,
                "params": {k: v for k, v in self.params.items() if k != "desc"}, "desc": self.params.get("desc"),
                "goal": [round(v, 2) for v in self.goal], "radius": self.radius}


def limits() -> dict[str, Any]:
    from planner import sim

    return {"airspeed_mps": sim.V_H, "climb_mps": sim.V_UP, "descent_mps": sim.V_DOWN, "accel_h": sim.A_H,
            "accel_v": sim.A_V, "max_time_s": sim.MAX_T, "max_waypoints": sim.MAX_WAYPOINTS,
            "waypoint_tolerance_m": sim.WP_TOL, "drone_radius_m": sim.DRONE_R}


def _pick_task(scene: Scene, rng: random.Random, prefer_typed: float = 0.85):
    """(target, goal_type, params, desc, goal) with a description that is unique in the scene."""
    polys = any(lm.poly for lm in scene.landmarks)
    targets = [lm for lm in scene.landmarks if not lm.edge]
    rng.shuffle(targets)
    typed = [t for t in targets if t.kind not in GENERIC_KINDS]
    generic = [t for t in targets if t.kind in GENERIC_KINDS]
    order = typed + generic if rng.random() < prefer_typed else generic + typed
    for target in order[:60]:
        descs = _scene_descriptions(scene, target) if polys else _unique_descriptions(scene, target)
        if not descs:
            continue
        rng.shuffle(descs)
        goal_types = ["roof", "above", "side"] if target.obstacle else ["land", "above"]
        rng.shuffle(goal_types)
        for goal_type in goal_types:
            params: dict[str, Any] = {}
            if goal_type == "above":
                params["n"] = rng.choice([5, 8, 10, 12, 15, 20])
            if goal_type == "side":
                params["dir"] = rng.choice(list(DIRECTIONS))
                params["a"] = rng.choice([5, 8, 10, 12, 15])
            goal = goal_for(target, goal_type, params)
            if not _goal_is_clear(scene, target, goal_type, goal):
                continue
            own = [d for d in descs if d["kind"] == target.kind]
            pool = own if own and rng.random() < 0.7 else descs
            rich = [d for d in pool if len(d) > 1]
            desc = (rich if rich and rng.random() < 0.8 else pool)[0]
            return target, goal_type, params, desc, goal
    return None


def render_instruction(desc: dict[str, Any], goal_type: str, params: dict[str, Any], rng: random.Random,
                       has_nfz: bool, windy: bool) -> str:
    d = render_description(desc, rng)
    tmpl = rng.choice(TEMPLATES[goal_type] + EXTRA_TEMPLATES[goal_type])
    text = tmpl.format(d=d, n=params.get("n"), a=params.get("a"), dir=params.get("dir"))
    pre = rng.choice(PREFIXES)
    if pre:
        text = pre + text
    if has_nfz and rng.random() < 0.6:
        text += " " + rng.choice(NFZ_SUFFIX)
    if windy and rng.random() < 0.3:
        text += " " + rng.choice(WIND_SUFFIX)
    return text


def reference_flight(scene: Scene, target_id: str, goal: tuple[float, float, float], radius: float,
                     no_fly: list[dict[str, Any]], wind: dict[str, Any], seed: int) -> tuple[list[list[float]] | None, FlightResult | None]:
    try:
        wps = plan(scene, goal, scene.by_id(target_id), no_fly=no_fly)
    except RuntimeError:
        return None, None
    res = fly(scene, [tuple(w) for w in wps], goal, radius, seed=seed, no_fly=no_fly, wind=wind, keep_track=True)
    return wps, res


def make_round(seed: int, pool: dict[str, dict[str, Any]] | None = None, procedural_share: float = PROCEDURAL_SHARE,
               round_id: str | None = None) -> Round:
    rng = random.Random(seed)
    names = sorted(pool or {})
    for attempt in range(40):
        district, xf = None, None
        if names and rng.random() >= procedural_share:
            district = rng.choice(names)
            base = Scene.from_dict(pool[district]["scene"])
            xf = augment.random_transform(base.area_half, rng)
            scene = augment.transform_scene(base, xf, rng)
        else:
            scene = generate_scene(rng.randrange(1, 2**31 - 1))
            augment.shuffle_ids(scene.landmarks, rng)
        picked = _pick_task(scene, rng)
        if not picked:
            continue
        target, goal_type, params, desc, goal = picked
        start = augment.random_start(scene, goal, rng)
        if start is None:
            continue
        scene.start = start
        wind = augment.make_wind(rng)
        n_nfz = rng.choice(NFZ_COUNTS)
        for n in range(n_nfz, -1, -1):  # fewer zones if the reference cannot make it
            zones = augment.make_no_fly(start, goal, scene.area_half, rng, n) if n else []
            radius = GOAL_RADIUS[goal_type]
            wps, ref = reference_flight(scene, target.id, goal, radius, zones, wind, seed=seed)
            if ref is not None and ref.reached and not ref.nofly_s:
                text = render_instruction(desc, goal_type, params, rng, bool(zones),
                                          math.hypot(*wind["vector_10m"]) >= 4)
                rid = round_id or f"r{int(time.time())}-{seed % 1000000:06d}"
                return Round(round_id=rid, seed=seed, scene=scene, instruction=text, target_id=target.id,
                             goal_type=goal_type, params={**params, "desc": desc}, goal=goal, radius=radius,
                             no_fly=zones, wind=wind, district=district, transform=xf,
                             reference={"waypoints": wps, "flight": ref.to_dict(), "track": ref.track,
                                        **score_components(ref, scene, goal, radius, ref.time_s)})
    raise RuntimeError("could not build a round")


# ------------------------------------------------------------------ scoring of miner answers
def score_answer(rnd: Round, answer: dict[str, Any] | None, idx: int = 0, keep_track: bool = True) -> dict[str, Any]:
    """Fly one miner answer and score it. Never raises: malformed answers score 0 with an error."""
    out: dict[str, Any] = {"score": 0.0}
    if not isinstance(answer, dict):
        out["error"] = "no_answer"
        return out
    if answer.get("error"):
        out["error"] = f"miner_error:{str(answer['error'])[:200]}"
    try:
        wps = parse_waypoints(answer.get("waypoints"))
    except (ValueError, TypeError) as e:
        out["error"] = f"bad_waypoints:{e}"
        return out
    res = fly(rnd.scene, wps, rnd.goal, rnd.radius, seed=rnd.seed * 31 + idx + 1, keep_track=keep_track,
              no_fly=rnd.no_fly, wind=rnd.wind)
    comp = score_components(res, rnd.scene, rnd.goal, rnd.radius, rnd.reference.get("flight", {}).get("time_s"))
    out.update(comp)
    out["flight"] = res.to_dict()
    if keep_track:
        out["track"] = res.track
    tid = answer.get("target_id")
    out["target_id"] = tid if isinstance(tid, str) else None
    out["target_ok"] = out["target_id"] == rnd.target_id
    out["goal_type"] = answer.get("goal_type") if isinstance(answer.get("goal_type"), str) else None
    out["waypoints"] = [[round(a, 2), round(b, 2), round(c, 2)] for a, b, c in wps]
    return out
