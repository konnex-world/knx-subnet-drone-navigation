"""Status journal of the validator, read by scripts/status_api.py (the public JSON API of the site).

Directory PLANNER_STATUS_DIR (default /app/logs/status):
  rounds.jsonl          one summary line per round
  rounds/<round_id>.json  full round: scene, constraints, truth, reference, every miner's answer and flight
  weights.jsonl         one line per set_weights attempt
  validator.json        latest snapshot (mode, uid, hotkey, block, moving-average scores...)
Nothing here may raise into the validator loop.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
KEEP_DETAILS = int(os.environ.get("PLANNER_KEEP_ROUNDS", "300"))
_MAX_BYTES = 8 * 1024 * 1024


def status_dir() -> Path:
    return Path(os.environ.get("PLANNER_STATUS_DIR") or "/app/logs/status")


def utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts if ts is not None else time.time()))


def _trim(path: Path) -> None:
    try:
        if path.stat().st_size < _MAX_BYTES:
            return
        lines = path.read_text(encoding="utf-8").splitlines()[-5000:]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def append(kind: str, row: dict[str, Any]) -> None:
    try:
        d = status_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{kind}.jsonl"
        line = json.dumps({"ts": utc_iso(), **row}, ensure_ascii=False, default=str, separators=(",", ":"))
        with _LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            _trim(path)
    except Exception:  # noqa: BLE001
        pass


def _atomic_write(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def write_snapshot(row: dict[str, Any]) -> None:
    try:
        d = status_dir()
        d.mkdir(parents=True, exist_ok=True)
        _atomic_write(d / "validator.json", {"ts": utc_iso(), **row})
    except Exception:  # noqa: BLE001
        pass


def write_round(detail: dict[str, Any]) -> None:
    """Full round detail + a summary line; keeps the newest KEEP_DETAILS detail files."""
    try:
        d = status_dir() / "rounds"
        d.mkdir(parents=True, exist_ok=True)
        _atomic_write(d / f"{detail['round_id']}.json", detail)
        append("rounds", round_summary(detail))
        files = sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for p in files[:-KEEP_DETAILS]:
            p.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass


def round_summary(detail: dict[str, Any]) -> dict[str, Any]:
    miners = detail.get("miners") or []
    scores = [m.get("result", {}).get("score", 0.0) for m in miners]
    answered = [m for m in miners if m.get("result", {}).get("flight")]
    return {
        "round_id": detail["round_id"], "mode": detail.get("mode"), "netuid": detail.get("netuid"),
        "district": (detail.get("district") or {}).get("name"), "title": (detail.get("district") or {}).get("title"),
        "instruction": detail.get("instruction"), "goal_type": (detail.get("truth") or {}).get("goal_type"),
        "no_fly": len((detail.get("constraints") or {}).get("no_fly") or []),
        "wind": (detail.get("constraints") or {}).get("wind", {}).get("vector_10m"),
        "miners": len(miners), "answered": len(answered),
        "best": round(max(scores), 4) if scores else 0.0,
        "mean": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "reference": (detail.get("reference") or {}).get("score"),
        "nofly_violations": sum(1 for m in answered if m["result"]["flight"].get("nofly_s")),
        "collisions": sum(1 for m in answered if m["result"]["flight"].get("collision")),
        "scores": [{"uid": m.get("uid"), "score": m.get("result", {}).get("score", 0.0)} for m in miners],
    }


def round_detail(rnd: Any, miners: list[dict[str, Any]], mode: str, netuid: int | None,
                 validator: dict[str, Any] | None, pool_meta: dict[str, Any] | None) -> dict[str, Any]:
    """Serializable round for the site (rnd: planner.rounds.Round)."""
    pub = rnd.public()
    district = None
    if rnd.district:
        meta = (pool_meta or {}).get(rnd.district) or {}
        district = {"name": rnd.district, "title": meta.get("title"), "city": meta.get("city"),
                    "center": meta.get("center"), "half": meta.get("half")}
    ref = dict(rnd.reference)
    return {
        "round_id": rnd.round_id, "ts": utc_iso(rnd.created), "mode": mode, "netuid": netuid,
        "protocol": pub["protocol"], "validator": validator or {}, "district": district, "transform": rnd.transform,
        "instruction": rnd.instruction, "scene": pub["scene"], "start": pub["start"],
        "constraints": {"no_fly": rnd.no_fly, "wind": rnd.wind}, "truth": rnd.truth(), "reference": ref,
        "miners": miners, "attribution": pub["scene"].get("attribution"),
    }
