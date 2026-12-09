"""Small JSONL journal of validator rounds and weight sets.

Read by the public drone-subnet status API (``scripts/drone_status_api.py``), which serves
``/api/home/summary`` and ``/api/home/api-requests`` for the Drones Subnet page.

Files (directory ``DRONE_STATUS_DIR``, default ``/app/logs/status``):
  - ``rounds.jsonl``  — one line per validator forward round
  - ``weights.jsonl`` — one line per set_weights attempt
  - ``validator.json`` — latest snapshot (overwritten)
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_MAX_LINES = 20000


def status_dir() -> Path:
    return Path(os.environ.get("DRONE_STATUS_DIR") or "/app/logs/status")


def _utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts if ts is not None else time.time()))


def _trim(path: Path) -> None:
    try:
        if path.stat().st_size < 8 * 1024 * 1024:
            return
        lines = path.read_text(encoding="utf-8").splitlines()[-_MAX_LINES // 2 :]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def append(kind: str, row: dict[str, Any]) -> None:
    """Append ``row`` to ``<status_dir>/<kind>.jsonl``. Never raises."""
    try:
        d = status_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{kind}.jsonl"
        out = {"ts": _utc_iso(), **row}
        with _LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
            _trim(path)
    except Exception:  # noqa: BLE001 — journal must never break the validator
        pass


def write_snapshot(row: dict[str, Any]) -> None:
    try:
        d = status_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "validator.json.tmp"
        tmp.write_text(json.dumps({"ts": _utc_iso(), **row}, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(d / "validator.json")
    except Exception:  # noqa: BLE001
        pass


def validator_snapshot(validator_self: Any) -> dict[str, Any]:
    """Chain-facing facts about this validator from its cached metagraph."""
    out: dict[str, Any] = {}
    try:
        mg = validator_self.metagraph
        uid = int(validator_self.uid)
        n = int(mg.n.item())
        out.update(
            {
                "netuid": int(validator_self.config.netuid),
                "hotkey": str(validator_self.wallet.hotkey.ss58_address),
                "uid": uid,
                "block": int(validator_self.block),
                "metagraph_n": n,
                "serving_axons": int(sum(1 for a in mg.axons if a.is_serving)),
                "validator_permit": bool(mg.validator_permit[uid]),
                "stake": float(mg.S[uid]),
                "last_update": int(mg.last_update[uid]),
                "validators_with_permit": int(sum(1 for i in range(n) if mg.validator_permit[i])),
            }
        )
    except Exception as e:  # noqa: BLE001
        out["snapshot_error"] = repr(e)
    return out
