"""Public read-only JSON API of the drone planner subnet (feeds planner.testnet.konnex.world).

    python scripts/status_api.py --host 0.0.0.0 --port 8796 \
        --status-dir /app/logs/status --districts-dir /app/data/districts

GET (with or without the /planner/api prefix):
  /health                  ok + age of the last round
  /summary                 validator snapshot (mode dry|live, leaderboard, weights) + last rounds
  /rounds?limit=30         round summaries, newest first
  /rounds/latest           newest full round
  /rounds/<round_id>       full round: scene, constraints, truth, reference, answers, flights, scores
  /districts               district index (title, city, centre, stats)
  /districts/<name>        render layers of a district in its own frame (roads, rails, rivers, areas;
                           building styles keyed by OSM id: facade / roof colour, parts, holes)
  /weights?limit=20        set_weights journal

Only the standard library; reads files written by planner.journal. CORS: origins from
PLANNER_CORS_ORIGINS (comma separated; "*" allowed) plus *.vercel.app previews of the site project.
Map data (c) OpenStreetMap contributors, ODbL 1.0.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ATTRIBUTION = {"text": "© OpenStreetMap contributors", "license": "ODbL 1.0",
               "url": "https://www.openstreetmap.org/copyright"}
DEFAULT_ORIGINS = "https://planner.testnet.konnex.world,http://localhost:8000,http://127.0.0.1:8000,http://localhost:5173"
PREVIEW_RE = re.compile(r"^https://knx-drone-planner[a-z0-9-]*\.vercel\.app$")
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


class Store:
    def __init__(self, status_dir: str, districts_dir: str) -> None:
        self.status = Path(status_dir)
        self.districts = Path(districts_dir)
        self._dcache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def _json(self, p: Path) -> Any:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def summaries(self, limit: int) -> list[dict[str, Any]]:
        p = self.status / "rounds.jsonl"
        try:
            with p.open("rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 2_000_000))
                lines = f.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return []
        out = []
        for ln in reversed(lines):
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
            if len(out) >= limit:
                break
        return out

    def round(self, rid: str) -> Any:
        if rid == "latest":
            s = self.summaries(1)
            if not s:
                return None
            rid = s[0]["round_id"]
        if not SAFE_ID.match(rid):
            return None
        return self._json(self.status / "rounds" / f"{rid}.json")

    def snapshot(self) -> Any:
        return self._json(self.status / "validator.json") or {}

    def weights(self, limit: int) -> list[Any]:
        try:
            lines = (self.status / "weights.jsonl").read_text(encoding="utf-8").splitlines()[-limit:]
        except OSError:
            return []
        out = []
        for ln in reversed(lines):
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
        return out

    def district(self, name: str) -> dict[str, Any] | None:
        if not SAFE_ID.match(name):
            return None
        p = self.districts / f"{name}.json"
        try:
            mt = p.stat().st_mtime
        except OSError:
            return None
        with self._lock:
            hit = self._dcache.get(name)
            if hit and hit[0] == mt:
                return hit[1]
        d = self._json(p)
        if not isinstance(d, dict):
            return None
        out = {k: d.get(k) for k in ("district", "title", "city", "center", "half", "fetched", "stats", "layers",
                                     "attribution", "license")}
        # round scenes carry shuffled ids but keep the OSM provenance ("way/123"): re-key building styles by it
        layers = dict(out.get("layers") or {})
        bviz = layers.pop("buildings", None) or {}
        by_osm: dict[str, Any] = {}
        for lm in (d.get("scene") or {}).get("landmarks", []):
            if lm.get("osm") and lm.get("id") in bviz and lm["osm"] not in by_osm:
                by_osm[lm["osm"]] = bviz[lm["id"]]
        layers["buildings_by_osm"] = by_osm
        out["layers"] = layers
        with self._lock:
            self._dcache[name] = (mt, out)
        return out

    def district_index(self) -> list[dict[str, Any]]:
        out = []
        try:
            files = sorted(self.districts.glob("*.json"))
        except OSError:
            return out
        for p in files:
            d = self.district(p.stem)
            if d:
                out.append({k: d.get(k) for k in ("district", "title", "city", "center", "half", "fetched", "stats")})
        return out


def make_handler(store: Store, origins: set[str]):
    class H(BaseHTTPRequestHandler):
        server_version = "knx-planner-status/1.0"

        def log_message(self, fmt, *args):  # noqa: D401
            pass

        def _cors(self) -> None:
            o = self.headers.get("Origin") or ""
            if "*" in origins:
                self.send_header("Access-Control-Allow-Origin", "*")
            elif o and (o in origins or PREVIEW_RE.match(o)):
                self.send_header("Access-Control-Allow-Origin", o)
                self.send_header("Vary", "Origin")

        def _send(self, code: int, obj: Any, max_age: int = 15) -> None:
            b = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", f"public, max-age={max_age}")
            self._cors()
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):  # noqa: N802
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept, Cache-Control")
            self.send_header("Access-Control-Max-Age", "86400")
            self.end_headers()

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            path = u.path
            if path.startswith("/planner/api"):
                path = path[len("/planner/api"):]
            path = path.rstrip("/") or "/"
            q = parse_qs(u.query)

            def qint(k: str, d: int, hi: int) -> int:
                try:
                    return max(1, min(hi, int(q.get(k, [d])[0])))
                except ValueError:
                    return d

            try:
                if path in ("/", "/health"):
                    s = store.summaries(1)
                    snap = store.snapshot()
                    return self._send(200, {"ok": True, "mode": snap.get("mode"), "last_round": s[0]["round_id"] if s else None,
                                            "last_round_ts": s[0].get("ts") if s else None, "attribution": ATTRIBUTION}, 5)
                if path == "/summary":
                    return self._send(200, {"validator": store.snapshot(), "rounds": store.summaries(qint("limit", 20, 200)),
                                            "weights": store.weights(5), "attribution": ATTRIBUTION}, 10)
                if path == "/rounds":
                    return self._send(200, {"rounds": store.summaries(qint("limit", 30, 300)), "attribution": ATTRIBUTION}, 10)
                if path.startswith("/rounds/"):
                    d = store.round(path.split("/", 2)[2])
                    return self._send(200, d, 10 if path.endswith("latest") else 3600) if d else self._send(404, {"error": "round not found"})
                if path == "/districts":
                    return self._send(200, {"districts": store.district_index(), "attribution": ATTRIBUTION}, 600)
                if path.startswith("/districts/"):
                    d = store.district(path.split("/", 2)[2])
                    return self._send(200, d, 3600) if d else self._send(404, {"error": "district not found"})
                if path == "/weights":
                    return self._send(200, {"weights": store.weights(qint("limit", 20, 200))}, 30)
                return self._send(404, {"error": "not found"})
            except BrokenPipeError:
                pass
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": type(e).__name__})

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8796)
    ap.add_argument("--status-dir", default=os.environ.get("PLANNER_STATUS_DIR", "/app/logs/status"))
    ap.add_argument("--districts-dir", default=os.environ.get("PLANNER_DISTRICTS_DIR", "/app/data/districts"))
    a = ap.parse_args()
    origins = {o.strip() for o in os.environ.get("PLANNER_CORS_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()}
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(Store(a.status_dir, a.districts_dir), origins))
    srv.daemon_threads = True
    print(f"status api on {a.host}:{a.port} (status {a.status_dir}, districts {a.districts_dir})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
