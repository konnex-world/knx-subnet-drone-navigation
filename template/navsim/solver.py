"""Miner-side solver: ground the instruction in the scene, compute the goal, plan waypoints."""

from __future__ import annotations

import math
import time
from typing import Any

from template.navsim.grounding import ground
from template.navsim.planner import plan
from template.navsim.tasks import goal_for
from template.navsim.world import Scene

MODEL_NAME = "all-MiniLM-L6-v2 grounding + A* planner"


def solve(instruction: str, context: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    nav = context.get("navsim") or {}
    scene = Scene.from_dict(nav.get("scene") or {})
    if nav.get("start"):
        s = nav["start"]
        scene.start = (float(s[0]), float(s[1]), float(s[2]))
    g = ground(instruction, scene)
    goal = goal_for(g.target, g.goal_type, g.params)
    wps = plan(scene, goal, g.target)
    # legacy v1 action id: first horizontal move direction relative to +y ("forward")
    dx, dy = wps[1][0] - wps[0][0] if len(wps) > 1 else 0.0, wps[1][1] - wps[0][1] if len(wps) > 1 else 0.0
    action_id = 4 if (abs(dx) < 1e-6 and abs(dy) < 1e-6) else 1
    return {
        "mode": "navsim",
        "action_id": action_id,
        "label": "navsim_plan",
        "confidence": g.confidence,
        "explain": f"target {g.target.id} ({g.target.kind}), goal {g.goal_type} {g.params}",
        "navsim": {
            "version": 2,
            "target_id": g.target.id,
            "goal_type": g.goal_type,
            "params": g.params,
            "goal": [round(v, 2) for v in goal],
            "waypoints": wps,
            "parse": g.parse,
            "model": MODEL_NAME,
            "solve_ms": int((time.time() - t0) * 1000),
            "est_path_m": round(sum(math.dist(a, b) for a, b in zip(wps, wps[1:])), 1),
        },
    }
