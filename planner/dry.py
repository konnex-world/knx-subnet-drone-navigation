"""Dry run without a chain: the same rounds, answers and scores, transported over plain HTTP.

  miner:      python neurons/miner.py --dry.http_port 8099          (POST /solve, GET /health)
  validator:  python neurons/validator.py --dry.miners base=http://planner-miner:8099,...

The validator journals rounds with mode "dry" and computes the moving-average scores and the weights it
WOULD set; nothing is signed or sent to a chain. Used before the subnet is registered and in tests.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from planner import PROTOCOL, journal, wire
from planner.pool import load_pool
from planner.rounds import make_round, score_answer


# ------------------------------------------------------------------ miner side
def serve_miner(port: int, strategy: str | None = None, host: str = "0.0.0.0") -> None:
    from planner.solver import solve

    lock = threading.Lock()  # one solve at a time (torch uses 1 thread anyway)

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: D401
            pass

        def _send(self, code: int, obj: Any) -> None:
            b = json.dumps(obj, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):  # noqa: N802
            self._send(200, {"ok": True, "protocol": PROTOCOL, "strategy": strategy or os.environ.get("PLANNER_MINER_STRATEGY", "astar")})

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/solve":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                fields = json.loads(self.rfile.read(min(n, 8 * 1024 * 1024)))
                payload = wire.payload_from_fields(fields)
                with lock:
                    ans = solve(payload, strategy)
                self._send(200, {**wire.answer_fields(ans), "extra": {k: ans.get(k) for k in ("parse", "solve_ms", "goal")}})
            except Exception as e:  # noqa: BLE001
                self._send(200, {"miner_error": f"{type(e).__name__}: {e}"[:300]})

    print(f"dry miner on {host}:{port} strategy={strategy or os.environ.get('PLANNER_MINER_STRATEGY', 'astar')}", flush=True)
    ThreadingHTTPServer((host, port), H).serve_forever()


def serve_miners(spec: str, host: str = "0.0.0.0") -> None:
    """Several strategies in one process (they share the encoder): "astar:8099,ignore_nofly:8100,direct:8101"."""
    parts = [p.strip().split(":") for p in spec.split(",") if p.strip()]
    for strat, port in parts[1:]:
        threading.Thread(target=serve_miner, args=(int(port), strat, host), daemon=True).start()
    serve_miner(int(parts[0][1]), parts[0][0], host)


# ------------------------------------------------------------------ validator side
def _post(url: str, fields: dict[str, Any], timeout: float) -> tuple[dict[str, Any] | None, float, str]:
    t0 = time.time()
    req = urllib.request.Request(url.rstrip("/") + "/solve", data=json.dumps(fields).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()), time.time() - t0, "ok"
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as e:
        return None, time.time() - t0, f"{type(e).__name__}"


def parse_miners(spec: str) -> list[tuple[str, str]]:
    out = []
    for i, part in enumerate(x.strip() for x in spec.split(",") if x.strip()):
        name, _, url = part.partition("=") if "=" in part else (f"miner{i}", "", part)
        out.append((name, url))
    return out


def run_dry_validator(miners: list[tuple[str, str]], interval: float, timeout: float, pool_dir: str | None,
                      rounds: int | None = None, alpha: float = 0.3, procedural_share: float | None = None) -> None:
    pool = load_pool(pool_dir)
    pool_meta = {k: {"title": v.get("title"), "city": v.get("city"), "center": v.get("center"), "half": v.get("half")}
                 for k, v in pool.items()}
    print(f"dry validator: {len(pool)} districts, miners {miners}", flush=True)
    ema = [0.0] * len(miners)
    last = [None] * len(miners)
    started = journal.utc_iso()
    total = 0
    while rounds is None or total < rounds:
        t_start = time.time()
        try:
            seed = random.randint(1, 2**31 - 1)
            kw = {} if procedural_share is None else {"procedural_share": procedural_share}
            rnd = make_round(seed, pool, **kw)
            fields = wire.request_fields(rnd.public())
            entries = []
            for uid, (name, url) in enumerate(miners):
                resp, lat, status = _post(url, fields, timeout)
                ans = wire.answer_from_fields(resp) if resp else None
                res = score_answer(rnd, ans, uid)
                ema[uid] = alpha * res["score"] + (1 - alpha) * ema[uid]
                last[uid] = res["score"]
                entries.append({"uid": uid, "hotkey": f"dry-{name}", "name": name, "status": status,
                                "latency_s": round(lat, 3),
                                "answer": {k: (ans or {}).get(k) for k in ("target_id", "goal_type", "model", "confidence")}
                                | {"waypoints": (ans or {}).get("waypoints"), "extra": (resp or {}).get("extra")},
                                "result": res})
            total += 1
            detail = journal.round_detail(rnd, entries, "dry", None, {"uid": None, "hotkey": "dry-validator"}, pool_meta)
            journal.write_round(detail)
            s = sum(ema) or 1.0
            journal.write_snapshot({
                "mode": "dry", "protocol": PROTOCOL, "netuid": None, "started": started, "rounds_total": total,
                "last_round": rnd.round_id, "interval_s": interval, "districts": sorted(pool),
                "leaderboard": [{"uid": i, "hotkey": f"dry-{n}", "name": n, "ema": round(ema[i], 4), "last": last[i],
                                 "weight": round(ema[i] / s, 4)} for i, (n, _) in enumerate(miners)],
            })
            print(f"round {rnd.round_id} {rnd.district or 'procedural'}: "
                  + ", ".join(f"{e['name']}={e['result']['score']:.3f}" for e in entries) + f" | {rnd.instruction}", flush=True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        if rounds is not None and total >= rounds:
            break
        time.sleep(max(1.0, interval - (time.time() - t_start)))
