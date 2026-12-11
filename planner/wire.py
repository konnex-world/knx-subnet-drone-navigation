"""Protocol v3 on the wire: the request/answer fields of PlannerSynapse as plain dicts.

Kept free of bittensor so the dry-run HTTP path and the tests use exactly the same conversion.
"""

from __future__ import annotations

import json
from typing import Any

REQUEST_FIELDS = ("protocol", "task_id", "instruction", "scene_json", "start", "constraints_json")
ANSWER_FIELDS = ("target_id", "goal_type", "waypoints", "confidence", "model", "miner_error")


def request_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Round.public() -> PlannerSynapse request fields (scene / constraints as compact JSON strings)."""
    return {
        "protocol": payload["protocol"], "task_id": payload["task_id"], "instruction": payload["instruction"],
        "scene_json": json.dumps(payload["scene"], separators=(",", ":"), ensure_ascii=False),
        "start": payload["start"],
        "constraints_json": json.dumps(payload["constraints"], separators=(",", ":"), ensure_ascii=False),
    }


def payload_from_fields(f: dict[str, Any]) -> dict[str, Any]:
    """PlannerSynapse request fields -> the payload dict planner.solver.solve() takes."""
    scene = json.loads(f.get("scene_json") or "{}")
    cons = json.loads(f.get("constraints_json") or "{}")
    return {"protocol": f.get("protocol"), "task_id": f.get("task_id"), "instruction": f.get("instruction") or "",
            "scene": scene, "start": f.get("start") or scene.get("start"), "constraints": cons}


def answer_fields(ans: dict[str, Any]) -> dict[str, Any]:
    return {"target_id": ans.get("target_id"), "goal_type": ans.get("goal_type"), "waypoints": ans.get("waypoints"),
            "confidence": ans.get("confidence"), "model": ans.get("model"), "miner_error": ans.get("error")}


def answer_from_fields(f: dict[str, Any]) -> dict[str, Any]:
    out = {k: f.get(k) for k in ("target_id", "goal_type", "waypoints", "confidence", "model")}
    if f.get("miner_error"):
        out["error"] = f["miner_error"]
    return out
