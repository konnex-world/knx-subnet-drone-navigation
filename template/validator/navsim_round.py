"""Validator round for protocol drone-nav-v2 (navsim): build the task, fly every answer, score."""

from __future__ import annotations

import json
import random
import time
import typing

import numpy as np

from template.navsim.sim import fly, parse_waypoints, score_flight
from template.navsim.tasks import Task, make_task
from template.protocol import DroneNavSynapse

LEGACY_SCORE = 0.02  # valid v1 answer (action id only): cannot be flown


def build_navsim_synapse(validator_step: int) -> tuple[DroneNavSynapse, Task]:
    seed = random.randint(1, 2**31 - 1)
    task = make_task(seed)
    ctx = {"synthetic": True, "protocol": "drone-nav-v2", "validator_step": int(validator_step), **task.public_context()}
    syn = DroneNavSynapse(
        version="drone-nav-v2",
        instruction=task.instruction,
        task_id=f"nav-{int(time.time())}-{seed % 100000:05d}",
        synthetic_context_json=json.dumps(ctx, ensure_ascii=False, separators=(",", ":")),
    )
    return syn, task


def score_navsim_responses(task: Task, responses: list[typing.Any]) -> tuple[np.ndarray, list[dict[str, typing.Any]]]:
    raw: list[float] = []
    details: list[dict[str, typing.Any]] = []
    for idx, r in enumerate(responses):
        d: dict[str, typing.Any] = {"scorer_mode": "navsim", "valid_json": False, "action_id": None,
                                     "expected_action_id": None, "score_raw": 0.0}
        code = getattr(getattr(r, "dendrite", None), "status_code", None)
        d["status_code"] = int(code) if code is not None else None
        if code is not None and int(code) != 200:
            d["error"] = f"status_{code}"
            raw.append(0.0)
            details.append(d)
            continue
        txt = getattr(r, "miner_response_json", None)
        try:
            obj = json.loads(txt) if txt else None
        except (TypeError, ValueError):
            obj = None
        if not isinstance(obj, dict):
            d["error"] = "empty_or_bad_json"
            raw.append(0.0)
            details.append(d)
            continue
        d["valid_json"] = True
        d["action_id"] = obj.get("action_id")
        nav = obj.get("navsim")
        if not isinstance(nav, dict):
            d["error"] = "legacy_v1_answer"
            d["score_raw"] = LEGACY_SCORE
            raw.append(LEGACY_SCORE)
            details.append(d)
            continue
        try:
            wps = parse_waypoints(nav.get("waypoints"))
        except ValueError as e:
            d["error"] = f"bad_waypoints:{e}"
            raw.append(0.0)
            details.append(d)
            continue
        res = fly(task.scene, wps, task.goal, task.radius, seed=idx + 1)
        s = score_flight(res, task.scene, task.goal, task.radius)
        d.update({
            "score_raw": s,
            "flight": res.to_dict(),
            "target_id": nav.get("target_id"),
            "target_ok": nav.get("target_id") == task.target_id,
            "goal_type": nav.get("goal_type"),
        })
        raw.append(s)
        details.append(d)
    arr = np.array(raw, dtype=np.float32)
    total = float(arr.sum())
    if total <= 1e-9:
        return np.zeros(len(raw), dtype=np.float32), details
    return (arr / total).astype(np.float32), details
