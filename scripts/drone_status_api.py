#!/usr/bin/env python3
"""Drone subnet (netuid 4) public status API — replacement for the OpenFly UE dashboard's
read-only ``/api/*`` endpoints that the Drones Subnet page (subnets.testnet.konnex.world) calls
through ``https://testnet-rpc2.konnex.world:30443/openfly/``.

Stdlib only. Runs on the host (systemd), behind the :30443 nginx (``location /openfly/``).

Data sources (all read-only):
  - validator journal written by ``template/validator/status_journal.py``
    (``$DRONE_STATUS_DIR/{rounds,weights}.jsonl`` + ``validator.json``)
  - drone quest requests per day from the control-plane Postgres, via
    ``docker exec <pg container> psql`` (aggregate counts only, cached)

Endpoints:
  GET /api/health
  GET /api/home/summary[?wallet=<ss58>]
  GET /api/home/api-requests?range=days|weeks
  GET /api/reports[?limit=N]
  GET /api/drones, /api/state   — UE simulator is not deployed: always "offline" (no detail text)
"""

from __future__ import annotations

import calendar
import json
import os
import re
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

STATUS_DIR = Path(
    os.environ.get("DRONE_STATUS_DIR")
    or "/home/ubuntu/knx-west/drone-navigation/xsubnet-template/logs/status"
)
BIND = os.environ.get("DRONE_STATUS_BIND", "172.17.0.1")
PORT = int(os.environ.get("DRONE_STATUS_PORT", "8795"))
NETUID = int(os.environ.get("DRONE_NETUID", "4"))
PG_CONTAINER = os.environ.get("DRONE_STATUS_PG_CONTAINER", "konnex-testnet-staging-postgres")
PG_USER = os.environ.get("DRONE_STATUS_PG_USER", "konnex")
PG_DB = os.environ.get("DRONE_STATUS_PG_DB", "konnex_control_plane")
QUEST_REFRESH_SEC = int(os.environ.get("DRONE_STATUS_QUEST_REFRESH_SEC", "900"))
DOCS_URL = os.environ.get("DRONE_STATUS_DOCS_URL", "https://docs.konnex.world/subnets/drone-navigation")
MINER_BACKEND = os.environ.get("DRONE_STATUS_MINER_BACKEND", "cpu")
MINER_MODEL_NAME = os.environ.get(
    "DRONE_STATUS_MINER_MODEL_NAME", "all-MiniLM-L6-v2 grounding + A* planner"
)

HARDWARE_NA = "Hardware link backend is not deployed on testnet yet (OpenFly dashboard was GPU-only)"
SS58_RE = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{40,60}$")
ACTION_LABELS = {
    0: "stop", 1: "forward", 2: "turn_left", 3: "turn_right", 4: "ascend", 5: "descend",
    6: "strafe_left", 7: "strafe_right", 10: "photo",
}


def utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts if ts is not None else time.time()))


def tail_jsonl(path: Path, max_rows: int = 2000) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: deque[dict[str, Any]] = deque(maxlen=max_rows)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return list(rows)


def read_json(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def parse_ts(s: Any) -> float | None:
    try:
        return float(calendar.timegm(time.strptime(str(s)[:19], "%Y-%m-%dT%H:%M:%S")))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- control-plane quest counts
def psql(sql: str, variables: dict[str, str] | None = None, timeout: float = 60.0) -> list[list[str]]:
    cmd = ["docker", "exec", "-i", PG_CONTAINER, "psql", "-U", PG_USER, "-d", PG_DB,
           "-At", "-F", "\t", "-v", "ON_ERROR_STOP=1"]
    for k, v in (variables or {}).items():
        cmd += ["-v", f"{k}={v}"]
    res = subprocess.run(cmd, input=sql, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip()[:300])
    return [ln.split("\t") for ln in res.stdout.splitlines() if ln.strip()]


class QuestCounts:
    """Drone quest requests per UTC day (last ~90 days), refreshed in background."""

    def __init__(self) -> None:
        self.by_day: dict[str, int] = {}
        self.updated_at: str | None = None
        self.error: str | None = None
        self._wallet_cache: dict[str, tuple[float, int]] = {}
        self._lock = threading.Lock()

    def refresh(self) -> None:
        since = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 90 * 86400))
        try:
            rows = psql(
                "select left(created_at,10), count(*) from quest_drone_requests "
                "where created_at >= :'since' group by 1 order by 1;\n",
                {"since": since},
            )
            with self._lock:
                self.by_day = {r[0]: int(r[1]) for r in rows if len(r) == 2}
                self.updated_at = utc_iso()
                self.error = None
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.error = f"{type(e).__name__}: {e}"

    def loop(self) -> None:
        while True:
            self.refresh()
            time.sleep(QUEST_REFRESH_SEC)

    def wallet_count(self, wallet: str) -> int | None:
        now = time.time()
        with self._lock:
            hit = self._wallet_cache.get(wallet)
            if hit and now - hit[0] < 120:
                return hit[1]
        try:
            rows = psql(
                "select count(*) from quest_drone_requests where knx_wallet = :'w';\n",
                {"w": wallet},
                timeout=15,
            )
            n = int(rows[0][0]) if rows else 0
        except Exception:  # noqa: BLE001
            return None
        with self._lock:
            if len(self._wallet_cache) > 5000:
                self._wallet_cache.clear()
            self._wallet_cache[wallet] = (now, n)
        return n

    def snapshot(self) -> tuple[dict[str, int], str | None, str | None]:
        with self._lock:
            return dict(self.by_day), self.updated_at, self.error


QUEST = QuestCounts()


# ---------------------------------------------------------------- views
def validator_state() -> dict[str, Any]:
    snap = read_json(STATUS_DIR / "validator.json")
    rounds = tail_jsonl(STATUS_DIR / "rounds.jsonl", 500)
    weights = tail_jsonl(STATUS_DIR / "weights.jsonl", 200)
    now = time.time()
    last_round = rounds[-1] if rounds else None
    last_w_ok = next((w for w in reversed(weights) if w.get("ok")), None)
    hour_rounds = [r for r in rounds if (parse_ts(r.get("ts")) or 0) > now - 3600]
    return {
        "snapshot": snap,
        "rounds_total_recent": len(rounds),
        "rounds_last_hour": len(hour_rounds),
        "last_round": last_round,
        "last_round_age_sec": (now - parse_ts(last_round.get("ts"))) if last_round and parse_ts(last_round.get("ts")) else None,
        "last_weights": weights[-1] if weights else None,
        "last_weights_ok": last_w_ok,
        "last_weights_ok_age_sec": (now - parse_ts(last_w_ok.get("ts"))) if last_w_ok and parse_ts(last_w_ok.get("ts")) else None,
    }


def health() -> dict[str, Any]:
    v = validator_state()
    age = v["last_round_age_sec"]
    by_day, q_upd, q_err = QUEST.snapshot()
    return {
        "ok": age is not None and age < 3600,
        "service": "konnex-drone-status",
        "netuid": NETUID,
        "simulator": {"ue": "not_deployed", "detail": "OpenFly UE simulator needs a GPU host",
                      "navsim": "CPU navigation simulator (protocol drone-nav-v2) scores every round"},
        "validator": {
            "uid": v["snapshot"].get("uid"),
            "hotkey": v["snapshot"].get("hotkey"),
            "validator_permit": v["snapshot"].get("validator_permit"),
            "last_round_age_sec": age,
            "rounds_last_hour": v["rounds_last_hour"],
            "last_weights_ok_block": (v["last_weights_ok"] or {}).get("block"),
            "last_weights_ok_age_sec": v["last_weights_ok_age_sec"],
        },
        "miner": {"backend": MINER_BACKEND, "model_name": MINER_MODEL_NAME},
        "quest_counts": {"updated_at": q_upd, "error": q_err, "days": len(by_day)},
        "time": utc_iso(),
    }


def home_summary(wallet: str | None) -> dict[str, Any]:
    v = validator_state()
    by_day, _q_upd, _q_err = QUEST.snapshot()
    today = time.strftime("%Y-%m-%d", time.gmtime())
    minutes_today = max(1.0, (time.time() % 86400) / 60.0)
    rpm = by_day.get(today, 0) / minutes_today if by_day else None
    w = wallet if wallet and SS58_RE.match(wallet) else None
    reports_count: int | None
    if w:
        reports_count = QUEST.wallet_count(w)
    else:
        reports_count = v["rounds_total_recent"]
    last_round = v["last_round"] or {}
    return {
        "wallet": w,
        "wallet_source": "query" if w else "unavailable",
        "knx_balance": None,
        "knx_balance_source": "chain" if w else "wallet_required",
        "cu_ratio": 0.0,
        "cu_ratio_source": "not_configured",
        "compute_units": 0.0,
        "netuid": NETUID,
        "docs_url": DOCS_URL,
        "ue": {
            "status": "offline",
            "ready": False,
            "detail": None,
            "capture_label": None,
        },
        "ai": {
            "backend": MINER_BACKEND,
            "model_loaded": True,
            "model_status": "ready",
            "model_name": MINER_MODEL_NAME,
        },
        "reports_count": reports_count,
        "reports_source": "quest_drone_requests(wallet)" if w else "validator_rounds",
        "network_load_rpm": round(rpm, 2) if rpm is not None else None,
        "validator": {
            "uid": v["snapshot"].get("uid"),
            "validator_permit": v["snapshot"].get("validator_permit"),
            "last_round_at": last_round.get("ts"),
            "last_weights_ok_block": (v["last_weights_ok"] or {}).get("block"),
        },
        "updated_at": utc_iso(),
    }


def api_requests(range_mode: str) -> dict[str, Any]:
    mode = "weeks" if str(range_mode).lower().startswith("week") else "days"
    by_day, q_upd, q_err = QUEST.snapshot()
    now = int(time.time())
    if mode == "days":
        labels = [time.strftime("%Y-%m-%d", time.gmtime(now - (13 - i) * 86400)) for i in range(14)]
        counts = by_day
    else:
        counts = {}
        for day, n in by_day.items():
            try:
                tm = time.strptime(day, "%Y-%m-%d")
            except ValueError:
                continue
            key = time.strftime("%G-W%V", tm)
            counts[key] = counts.get(key, 0) + n
        labels = [time.strftime("%G-W%V", time.gmtime(now - i * 7 * 86400)) for i in range(11, -1, -1)]
    points = [{"label": lb, "value": int(counts.get(lb, 0))} for lb in labels]
    return {
        "range": mode,
        "source": "quest_drone_requests" if by_day else ("error" if q_err else "empty"),
        "points": points,
        "total": sum(p["value"] for p in points),
        "updated_at": q_upd or utc_iso(),
    }


def reports(limit: int) -> dict[str, Any]:
    rounds = tail_jsonl(STATUS_DIR / "rounds.jsonl", max(1, min(limit, 500)))
    snap = read_json(STATUS_DIR / "validator.json")
    items = []
    for r in reversed(rounds):
        miners = r.get("miners") or []
        v2 = r.get("protocol") == "drone-nav-v2"
        if v2:
            answered = [m for m in miners if m.get("reached") is not None]
        else:
            answered = [m for m in miners if m.get("action_id") is not None]
        best = max(answered, key=lambda m: float(m.get("score") or 0.0), default=None)
        aid = best.get("action_id") if best else None
        if v2:
            def _m(m: dict[str, Any]) -> str:
                if m.get("collision"):
                    how = f"crashed ({m.get('collision')})"
                elif m.get("reached"):
                    how = f"reached goal in {m.get('time_s')} s"
                else:
                    how = f"missed by {m.get('final_dist_m')} m"
                return f"uid {m.get('uid')}: {how}, score {m.get('score')}"
            stats = f"{len(answered)}/{len(miners)} miners flew; " + ", ".join(_m(m) for m in answered[:8])
            label = None
            if best:
                label = "reached goal" if best.get("reached") else ("crashed" if best.get("collision") else "missed goal")
        else:
            stats = f"{len(answered)}/{len(miners)} miners answered; " + ", ".join(
                f"uid {m.get('uid')}: {m.get('score')}" for m in answered[:8])
            label = ACTION_LABELS.get(aid) if isinstance(aid, int) else None
        items.append(
            {
                "id": str(r.get("task_id") or r.get("ts")),
                "datetime": r.get("ts"),
                "started_at": r.get("ts"),
                "wallet": "validator (synthetic task)",
                "prompt": r.get("instruction") or "",
                "steps": 1,
                "photos": [],
                "photo_urls": [],
                "status": "completed" if answered else "failed",
                "validator": f"uid {r.get('validator_uid')} {snap.get('hotkey', '')}".strip(),
                "miners_stats": stats,
                "ai_backend": MINER_BACKEND,
                "model_name": MINER_MODEL_NAME,
                "last_result": {
                    "ok": bool(answered),
                    "message": None if answered else "no miner answered",
                    "action_id": aid,
                    "label": label,
                    "terminal": True,
                },
                "metadata": {"block": r.get("block"), "netuid": NETUID, "protocol": r.get("protocol") or "drone-nav-v1",
                             "scene_seed": r.get("scene_seed"), "goal_type": r.get("goal_type")},
            }
        )
    return {"items": items, "count": len(items), "updated_at": utc_iso()}


def drones() -> dict[str, Any]:
    return {
        "items": [
            {
                "id": "ue-1",
                "label": "UnrealEngine Drone #1",
                "online": False,
                "status": "offline",
                "detail": None,
            }
        ],
        "updated_at": utc_iso(),
    }


def state() -> dict[str, Any]:
    return {
        "ue_ready": False,
        "ue_status": "offline",
        "ue_detail": None,
        "ai_backend": MINER_BACKEND,
        "model_loaded": True,
        "model_status": "ready",
        "busy": False,
        "updated_at": utc_iso(),
    }


# ---------------------------------------------------------------- HTTP
CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, OPTIONS",
    "Access-Control-Allow-Headers": "Authorization,Content-Type,Accept,Origin,User-Agent,Cache-Control",
    "Access-Control-Max-Age": "86400",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "konnex-drone-status/1"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet; nginx logs requests
        return

    def _send(self, code: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        for k, v in CORS.items():
            self.send_header(k, v)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items() if v}
        path = u.path.rstrip("/") or "/"
        if path.startswith("/openfly/"):
            path = path[len("/openfly"):]
        try:
            if path in ("/api/health", "/healthz", "/health"):
                self._send(200, health())
            elif path == "/api/home/summary":
                self._send(200, home_summary(q.get("wallet") or q.get("address")))
            elif path == "/api/home/api-requests":
                self._send(200, api_requests(q.get("range", "days")))
            elif path == "/api/reports":
                try:
                    limit = int(q.get("limit", "100"))
                except ValueError:
                    limit = 100
                self._send(200, reports(limit))
            elif path == "/api/drones":
                self._send(200, drones())
            elif path == "/api/state":
                self._send(200, state())
            elif path == "/api/hardware/state":
                self._send(200, {"status": "not_available", "profiles_count": 0, "latest_profile": None,
                                 "detail": HARDWARE_NA, "updated_at": utc_iso()})
            elif path == "/api/hardware/profiles":
                self._send(200, {"items": [], "count": 0, "detail": HARDWARE_NA, "updated_at": utc_iso()})
            else:
                self._send(404, {"ok": False, "error": "not_found", "path": path})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"ok": False, "error": f"{type(e).__name__}"})


    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        if path.startswith("/openfly/"):
            path = path[len("/openfly"):]
        # Read-only service: no outbound probes (would be an open TCP scanner) and no storage.
        if path in ("/api/hardware/probe", "/api/hardware/profile"):
            self._send(200, {"ok": False, "status": "not_available", "host": None, "port": None,
                             "latency_ms": None, "error": HARDWARE_NA, "checked_at": utc_iso()})
        else:
            self._send(405, {"ok": False, "error": "read_only", "detail": "UE dashboard actions are not deployed"})


def main() -> None:
    threading.Thread(target=QUEST.loop, daemon=True).start()
    srv = ThreadingHTTPServer((BIND, PORT), Handler)
    srv.daemon_threads = True
    print(f"konnex-drone-status listening on {BIND}:{PORT}, status dir {STATUS_DIR}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
