"""Reference (base) miner for protocol v3: ground the instruction, compute the goal, plan around no-fly zones.

    answer = solve(payload)   # payload = Round.public() / the fields of PlannerSynapse

Strategies (env PLANNER_MINER_STRATEGY, for testing how the validator separates good and bad miners):
  astar          encoder grounding + A* around buildings and no-fly zones (default, the base miner)
  ignore_nofly   same grounding, A* around buildings only (crosses no-fly zones)
  direct         same grounding, straight line at a safe altitude above everything (slow, long climb)
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

from planner import PROTOCOL
from planner.astar import plan
from planner.tasks import goal_for
from planner.world import Scene

MODEL_NAME = "all-MiniLM-L6-v2 grounding + A* planner (base miner)"


def scene_from_payload(payload: dict[str, Any]) -> Scene:
    scene = Scene.from_dict(payload.get("scene") or {})
    st = payload.get("start") or (payload.get("scene") or {}).get("start")
    if st:
        scene.start = (float(st[0]), float(st[1]), float(st[2]))
    return scene


def _direct(scene: Scene, goal: tuple[float, float, float]) -> list[list[float]]:
    alt = scene.max_height + 10.0
    sx, sy, _ = scene.start
    return [[sx, sy, alt], [goal[0], goal[1], alt], list(goal)]


def solve(payload: dict[str, Any], strategy: str | None = None) -> dict[str, Any]:
    from planner.grounding import ground  # torch is imported lazily (tests can stub this module)

    t0 = time.time()
    strategy = strategy or os.environ.get("PLANNER_MINER_STRATEGY", "astar")
    scene = scene_from_payload(payload)
    cons = payload.get("constraints") or {}
    no_fly = cons.get("no_fly") or []
    g = ground(str(payload.get("instruction", "")), scene)
    goal = goal_for(g.target, g.goal_type, g.params)
    if strategy == "direct":
        wps = _direct(scene, goal)
    else:
        wps = plan(scene, goal, g.target, no_fly=[] if strategy == "ignore_nofly" else no_fly)
    return {
        "protocol": PROTOCOL,
        "target_id": g.target.id,
        "goal_type": g.goal_type,
        "params": g.params,
        "goal": [round(v, 2) for v in goal],
        "waypoints": [[round(a, 2), round(b, 2), round(c, 2)] for a, b, c in wps],
        "confidence": g.confidence,
        "model": MODEL_NAME if strategy == "astar" else f"{MODEL_NAME} [{strategy}]",
        "parse": g.parse,
        "solve_ms": int((time.time() - t0) * 1000),
        "est_path_m": round(sum(math.dist(a, b) for a, b in zip(wps, wps[1:])), 1),
    }
