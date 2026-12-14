"""Validator-side organic HTTP API of protocol drone-nav-v1-macro (konnex/048).

Runs in a daemon thread of the validator process (own asyncio loop, own dendrite with the validator hotkey) when
``ORGANIC_HTTP_PORT`` is set. The v2 rounds and set_weights of the main loop are untouched; organic answers are only
journaled (``logs/status/organic.jsonl``), not scored into weights (that is the next step).

Endpoints (``Authorization: Bearer $ORGANIC_API_TOKEN``):
  GET  /organic/health
  POST /organic/step   one macro move: query miners -> hard safety rules -> LLM judge -> winner
  POST /organic/audit  proof-of-execution verdict for a finished command (first vs last frame + move log)
  POST /organic/mission/plan    mission mode (konnex/051): mission text + first frame -> checklist (judge LLM)
  POST /organic/mission/check_photo  mission mode: one photo + target + side facts -> ok / advice (strong judge, vision)
  POST /organic/mission/report  mission mode: photos + checklist + move log -> per-photo descriptions, summary (judge LLM)
  /organic/step also takes "mission": {checklist, photos, start_pose, ...} + "recent_frames_b64": the miners then see the
  whole mission context, the judge updates the checklist (response "checklist") and a "report" plan is rejected while a
  required item is open, unless the move budget is nearly used up.

Exposed only through nginx :30443 ``/drone-organic/`` on konnex-app; the container port is bound to 172.17.0.1.

Selection rule (also in the public docs):
  1. a plan must parse and pass the hard rules (floor / ceiling / flight area) - otherwise rejected
  2. the judge LLM scores every surviving plan 0-100 (overall, safety, task_match, speed) on the same frame
  3. winner = judge's best_index if its safety >= ORGANIC_MIN_SAFETY (default 50); else the highest overall among
     plans with safety >= ORGANIC_MIN_SAFETY; none -> no move (the drone hovers, the command stops)
  4. judge unavailable -> highest (confidence x (0.5 + miner incentive)) among rule-passing plans
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any

import bittensor as bt
from fastapi import FastAPI, HTTPException, Request

from template.organic import llm
from template.organic.plan import MISSION_ONLY_KINDS, MOTION_KINDS, PROTOCOL, default_limits, hard_safety, parse_plan, resolve_px, waypoints
from template.protocol import DroneMacroSynapse

_BIND_LOCAL = {"0.0.0.0", "::", "[::]", "127.0.0.1", ""}


def _status_dir() -> Path:
    return Path(os.environ.get("DRONE_STATUS_DIR", "logs/status"))


class OrganicService:
    def __init__(self, validator: Any):
        self.v = validator
        self.token = (os.environ.get("ORGANIC_API_TOKEN") or "").strip()
        self.timeout = float(os.environ.get("ORGANIC_MINER_TIMEOUT_S", "25"))
        self.min_safety = int(os.environ.get("ORGANIC_MIN_SAFETY", "50"))
        self.judge_model = os.environ.get("ORGANIC_JUDGE_MODEL", llm.DEFAULT_JUDGE_MODEL)
        self.strong_model = llm.strong_model()
        self.dendrite: bt.dendrite | None = None
        # uid -> last seen answering this synapse (status 200) / refusing (404 etc.)
        self.capable: dict[int, float] = {}
        self.not_capable: dict[int, float] = {}
        self.last_discover = 0.0
        self.lock = asyncio.Lock()
        self.stats = {"steps": 0, "audits": 0, "started": time.time(), "last_step": None}

    # ------------------------------------------------------------- miners

    def _serving_uids(self) -> list[int]:
        mg = self.v.metagraph
        out = []
        for uid in range(int(mg.n)):
            ax = mg.axons[uid]
            if getattr(ax, "is_serving", False) and int(getattr(ax, "port", 0) or 0) > 0:
                out.append(uid)
        own = getattr(self.v, "uid", None)
        return [u for u in out if u != own]

    def _axon(self, uid: int):
        import copy

        ax = self.v.metagraph.axons[uid]
        host = (os.environ.get("OPENFLY_VALIDATOR_MINER_AXON_HOST") or "").strip()
        ext = str(getattr(self.dendrite, "external_ip", "") or "")
        ip = str(getattr(ax, "ip", "") or "")
        if host and (ip in _BIND_LOCAL or (ext and ip == ext)):
            ax = copy.copy(ax)
            ax.ip = host
        return ax

    async def _call(self, uid: int, syn: DroneMacroSynapse, timeout: float) -> tuple[int, Any, float]:
        t0 = time.time()
        r = await self.dendrite.call(target_axon=self._axon(uid), synapse=syn.model_copy(), timeout=timeout,
                                     deserialize=False)
        return uid, r, (time.time() - t0) * 1000.0

    async def query(self, syn: DroneMacroSynapse, timeout: float, uids: list[int] | None = None,
                    deadline: float | None = None) -> list[tuple[int, Any, float]]:
        """Query axons (default: every serving one); stop waiting once every known-capable miner answered."""
        uids = self._serving_uids() if uids is None else uids
        tasks = {asyncio.create_task(self._call(u, syn, timeout)): u for u in uids}
        done_res: list[tuple[int, Any, float]] = []
        t0 = time.time()
        pending = set(tasks)
        capable = {u for u in uids if u in self.capable}
        t_second: float | None = None
        while pending:
            done, pending = await asyncio.wait(pending, timeout=0.25, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                try:
                    done_res.append(t.result())
                except Exception as e:  # noqa: BLE001
                    bt.logging.debug(f"organic call {tasks[t]}: {e}")
            answered = {u for u, _, _ in done_res}
            elapsed = time.time() - t0
            if capable and capable <= answered and elapsed > 0.5:
                break
            if deadline:  # speed: late miners are skipped once enough usable answers are in
                usable = [u for u, r, _ in done_res if getattr(getattr(r, "dendrite", None), "status_code", None) == 200
                          and not getattr(r, "miner_error", None)]
                if len(usable) >= 2 and t_second is None:
                    t_second = time.time()
                if t_second is not None and time.time() - t_second > float(os.environ.get("ORGANIC_STEP_GRACE_S", "1.0")):
                    break
                if usable and elapsed > deadline:
                    break
            if elapsed > timeout + 1:
                break
        for t in pending:
            t.cancel()
        for uid, r, _ms in done_res:
            code = getattr(getattr(r, "dendrite", None), "status_code", None)
            if code is not None and int(code) == 200:
                self.capable[uid] = time.time()
                self.not_capable.pop(uid, None)
            elif code is not None and int(code) in (404, 400, 401, 403):
                self.not_capable[uid] = time.time()
                self.capable.pop(uid, None)
        return done_res

    async def discover(self) -> None:
        """Cheap capability probe: empty instruction -> capable miners answer 200 with an error, no LLM call."""
        syn = DroneMacroSynapse(instruction="", task_id="probe", frame_jpeg_b64=None)
        self.last_discover = time.time()
        await self.query(syn, timeout=12)
        bt.logging.info(f"organic: capable miners {sorted(self.capable)}")

    # ------------------------------------------------------------- step

    async def step(self, body: dict[str, Any]) -> dict[str, Any]:
        t_start = time.time()
        frame = str(body.get("frame_jpeg_b64") or "")
        instruction = str(body.get("instruction") or "").strip()[:800]
        if not frame or not instruction:
            raise ValueError("frame_jpeg_b64 and instruction are required")
        limits = {**default_limits(), **(body.get("limits") or {})}
        pose = body.get("pose") or None
        history = body.get("history") or []
        mission = body.get("mission") if isinstance(body.get("mission"), dict) else None
        recent = [str(x) for x in (body.get("recent_frames_b64") or []) if x][-3:] if mission else []
        if mission:
            mission = {k: mission.get(k) for k in ("title", "checklist", "photos", "start_pose", "distance_from_start_m")}
            mission["checklist"] = [{"id": str(c.get("id")), "text": str(c.get("text") or "")[:200],
                                     "required": bool(c.get("required", True)), "done": bool(c.get("done")),
                                     "final": bool(c.get("final"))}
                                    for c in (mission.get("checklist") or []) if isinstance(c, dict)][:12]
            mission["photos"] = [{"n": p.get("n"), "caption": str(p.get("caption") or "")[:200], "step": p.get("step"),
                                  "pose": p.get("pose") if isinstance(p.get("pose"), dict) else None,
                                  "side": str(p.get("side") or "")[:10] or None, "checked": p.get("checked")}
                                 for p in (mission.get("photos") or []) if isinstance(p, dict)][-12:]
        keep = 14 if mission else 10
        syn = DroneMacroSynapse(
            instruction=instruction, task_id=str(body.get("task_id") or secrets.token_hex(6))[:64],
            step_index=int(body.get("step_index") or 0), max_steps=int(body.get("max_steps") or 6),
            frame_jpeg_b64=frame, ref_frame_jpeg_b64=body.get("ref_frame_jpeg_b64") or None,
            history_json=json.dumps(history[-keep:], ensure_ascii=True),
            pose_json=json.dumps(pose) if pose else None, limits_json=json.dumps(limits),
            mission_json=json.dumps(mission, ensure_ascii=True) if mission else None,
            recent_frames_json=json.dumps(recent, ensure_ascii=True) if recent else None,
        )
        # Signing + serialising the frame for ~50 axons costs seconds on this CPU, so a step only goes to miners
        # known to serve the synapse; the capability probe (no LLM call) re-runs every ORGANIC_DISCOVER_S.
        if not self.capable or time.time() - self.last_discover > float(os.environ.get("ORGANIC_DISCOVER_S", "600")):
            await self.discover()
        timeout = min(float(body.get("timeout_s") or self.timeout), 40.0)
        serving = set(self._serving_uids())
        raw = await self.query(syn, timeout, uids=[u for u in sorted(self.capable) if u in serving],
                               deadline=float(os.environ.get("ORGANIC_STEP_DEADLINE_S", "0")) or None)
        t_miners = time.time()
        mg = self.v.metagraph
        rows: list[dict[str, Any]] = []
        for uid, r, ms in raw:
            code = getattr(getattr(r, "dendrite", None), "status_code", None)
            if uid not in self.capable and not getattr(r, "plan_json", None):
                continue  # miners that do not serve the synapse are not listed
            row: dict[str, Any] = {
                "uid": uid, "hotkey": mg.hotkeys[uid], "model": getattr(r, "model", None),
                "status": int(code) if code is not None else None, "latency_ms": int(ms),
                "incentive": round(float(mg.I[uid]), 6), "stake": round(float(mg.S[uid]), 4),
            }
            err = getattr(r, "miner_error", None)
            if code is not None and int(code) != 200:
                row["error"] = f"status {code}: {getattr(getattr(r, 'dendrite', None), 'status_message', '')}"[:200]
            elif err:
                row["error"] = str(err)[:200]
            else:
                try:
                    plan = parse_plan(getattr(r, "plan_json", None) or "", limits)
                    if (plan.kind in MISSION_ONLY_KINDS or (plan.caption and plan.kind in MOTION_KINDS)) and not mission:
                        raise ValueError(f"{plan.kind} is only available in mission mode")
                    plan = resolve_px(plan, pose, limits)
                    row["plan"] = plan.to_dict()
                    row["_plan"] = plan
                    row["confidence"] = plan.confidence
                    bad = hard_safety(plan, pose, limits)
                    if bad:
                        row["rejected"] = "; ".join(bad)
                    if pose and plan.kind in MOTION_KINDS:
                        end = waypoints(plan, pose)[-1]
                        row["plan"]["predicted_end"] = {k: round(v, 2) for k, v in end.items()}
                except (ValueError, json.JSONDecodeError) as e:
                    row["error"] = f"bad plan: {e}"[:200]
            rows.append(row)
        rows.sort(key=lambda x: x["uid"])
        cands = [r for r in rows if "_plan" in r and "rejected" not in r]
        verdict = None
        judge_meta: dict[str, Any] = {}
        chosen: dict[str, Any] | None = None
        reason = ""
        if cands:
            try:
                verdict, judge_meta = await asyncio.to_thread(
                    llm.judge_candidates, instruction, frame,
                    [{"index": i, "plan": c["plan"]} for i, c in enumerate(cands)],
                    history=history, pose=pose, model=self.judge_model, mission=mission)
            except Exception as e:  # noqa: BLE001
                judge_meta = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            if verdict:
                for i, c in enumerate(cands):
                    c["judge"] = verdict["scores"].get(i)
                ok = [i for i, c in enumerate(cands) if c.get("judge") and c["judge"]["safety"] >= self.min_safety]
                for i, c in enumerate(cands):
                    if c.get("judge") and c["judge"]["safety"] < self.min_safety:
                        c["rejected"] = f"judge safety {c['judge']['safety']} < {self.min_safety}"
                best = verdict["best_index"]
                if best in ok:
                    chosen = cands[best]
                    reason = verdict["summary"] or "judge's choice"
                elif ok:
                    chosen = cands[max(ok, key=lambda i: cands[i]["judge"]["overall"])]
                    reason = "judge's pick was unsafe or missing; highest overall among safe plans. " + verdict["summary"]
                else:
                    reason = "judge found no safe plan: " + (verdict["summary"] or "")
            else:
                chosen = max(cands, key=lambda c: c["confidence"] * (0.5 + c["incentive"]))
                reason = "judge unavailable; highest confidence x (0.5 + incentive)"
        else:
            reason = "no usable plan from miners" if rows else "no miner serves drone-nav-v1-macro right now"
        checklist_out = None
        if mission:
            done = {c["id"] for c in mission["checklist"] if c["done"]}
            if verdict and verdict.get("checklist_done") is not None:
                done |= set(verdict["checklist_done"])  # items already done stay done
            checklist_out = [{**c, "done": c["id"] in done} for c in mission["checklist"]]
            missing = [c for c in checklist_out if c["required"] and not c["done"] and not c.get("final")]
            budget_left = int(syn.max_steps) - int(syn.step_index) - 1
            if chosen and chosen["_plan"].kind == "report" and missing and budget_left > 2:
                why = "mission not finished, still open: " + "; ".join(f"{c['id']} {c['text'][:60]}" for c in missing)
                chosen["rejected"] = why
                alt = [c for c in cands if c is not chosen and "rejected" not in c
                       and (not c.get("judge") or c["judge"]["safety"] >= self.min_safety)]
                if alt:
                    chosen = max(alt, key=lambda c: (c.get("judge") or {}).get("overall", c["confidence"] * 100))
                    reason = "report rejected (" + why + "); next best proposal"
                else:
                    chosen = None
                    reason = "report rejected (" + why + "); no other usable proposal"
        for r in rows:
            r.pop("_plan", None)
        out = {
            "protocol": PROTOCOL, "task_id": syn.task_id, "step_index": syn.step_index, "responses": rows,
            "chosen_uid": chosen["uid"] if chosen else None, "chosen_plan": chosen["plan"] if chosen else None,
            "reason": reason[:600], "judge_model": self.judge_model,
            "judge": {"summary": verdict["summary"] if verdict else None, "latency_ms": judge_meta.get("latency_ms"),
                      "cost_usd": judge_meta.get("cost_usd"), "error": judge_meta.get("error")},
            "timing_ms": {"miners": int((t_miners - t_start) * 1000), "total": int((time.time() - t_start) * 1000)},
            "validator_uid": getattr(self.v, "uid", None), "validator_hotkey": self.v.wallet.hotkey.ss58_address,
        }
        if checklist_out is not None:
            out["checklist"] = checklist_out
            out["progress"] = (verdict or {}).get("progress") or ""
            out["done_count"] = sum(1 for c in checklist_out if c["done"])
        self.stats["steps"] += 1
        self.stats["last_step"] = time.time()
        self._journal({"t": time.time(), "kind": "step", "task_id": syn.task_id, "step": syn.step_index,
                       "instruction": instruction[:200], "chosen_uid": out["chosen_uid"],
                       "responses": [{k: r.get(k) for k in ("uid", "model", "status", "latency_ms", "error", "rejected")}
                                     | {"summary": (r.get("plan") or {}).get("summary"),
                                        "judge": r.get("judge")} for r in rows],
                       "timing_ms": out["timing_ms"]})
        return out

    async def mission_plan(self, body: dict[str, Any]) -> dict[str, Any]:
        text = str(body.get("mission") or "").strip()
        if len(text) < 5:
            raise ValueError("mission text is required")
        res, meta = await asyncio.to_thread(llm.mission_plan, text, body.get("frame_jpeg_b64") or None,
                                            model=self.strong_model)
        self._journal({"t": time.time(), "kind": "mission_plan", "task_id": body.get("task_id"), "mission": text[:200],
                       "items": len(res["checklist"])})
        return {**res, "judge_model": self.judge_model, "latency_ms": meta.get("latency_ms"),
                "cost_usd": meta.get("cost_usd"), "validator_hotkey": self.v.wallet.hotkey.ss58_address}

    async def mission_report(self, body: dict[str, Any]) -> dict[str, Any]:
        photos = [{"n": p.get("n"), "caption": str(p.get("caption") or "")[:200], "step": p.get("step"),
                   "jpeg_b64": str(p["jpeg_b64"]), "facts": str(p.get("facts") or "")[:400]} for p in (body.get("photos") or []) if p.get("jpeg_b64")][:10]
        res, meta = await asyncio.to_thread(
            llm.mission_report, str(body.get("mission") or ""), body.get("checklist") or [], photos,
            [str(x) for x in (body.get("log_lines") or [])][:60], outcome=str(body.get("outcome") or ""),
            miner_text=str(body.get("miner_text") or ""), model=self.strong_model)
        self._journal({"t": time.time(), "kind": "mission_report", "task_id": body.get("task_id"),
                       "photos": len(photos), "verdict": res["verdict"]})
        return {**res, "judge_model": self.strong_model, "latency_ms": meta.get("latency_ms"),
                "cost_usd": meta.get("cost_usd"), "validator_hotkey": self.v.wallet.hotkey.ss58_address}

    async def mission_check_photo(self, body: dict[str, Any]) -> dict[str, Any]:
        if not body.get("jpeg_b64"):
            raise ValueError("jpeg_b64 is required")
        res, meta = await asyncio.to_thread(
            llm.check_photo, str(body.get("mission") or ""), str(body.get("caption") or ""), str(body.get("target") or ""),
            str(body.get("facts") or ""), str(body["jpeg_b64"]), model=self.strong_model)
        self._journal({"t": time.time(), "kind": "photo_check", "task_id": body.get("task_id"), "ok": res["ok"],
                       "advice": res["advice"]})
        return {**res, "judge_model": self.strong_model, "latency_ms": meta.get("latency_ms"),
                "validator_hotkey": self.v.wallet.hotkey.ss58_address}

    async def audit(self, body: dict[str, Any]) -> dict[str, Any]:
        v, meta = await asyncio.to_thread(
            llm.audit_execution, str(body.get("instruction") or ""), str(body["first_frame_jpeg_b64"]),
            str(body["last_frame_jpeg_b64"]), [str(x) for x in (body.get("log_lines") or [])][:30],
            model=self.judge_model)
        self.stats["audits"] += 1
        self._journal({"t": time.time(), "kind": "audit", "task_id": body.get("task_id"), **v})
        return {**v, "judge_model": self.judge_model, "latency_ms": meta.get("latency_ms"),
                "validator_hotkey": self.v.wallet.hotkey.ss58_address}

    def _journal(self, rec: dict[str, Any]) -> None:
        try:
            d = _status_dir()
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "organic.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass

    def health(self) -> dict[str, Any]:
        mg = self.v.metagraph
        return {"ok": True, "protocol": PROTOCOL, "judge_model": self.judge_model, "min_safety": self.min_safety,
                "capable_miners": [{"uid": u, "hotkey": mg.hotkeys[u], "seen": round(t)} for u, t in
                                   sorted(self.capable.items())],
                "validator_uid": getattr(self.v, "uid", None), **self.stats}


def _app(svc: OrganicService):
    # (FastAPI/Request imported at module level: with postponed annotations a local import is not resolvable)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def auth(req: Request) -> None:
        a = req.headers.get("authorization", "")
        tok = a[7:].strip() if a.lower().startswith("bearer ") else ""
        if not svc.token or not secrets.compare_digest(tok, svc.token):
            raise HTTPException(401, "bad token")

    @app.get("/organic/health")
    async def health(req: Request):
        auth(req)
        return svc.health()

    @app.post("/organic/step")
    async def step(req: Request):
        auth(req)
        body = await req.json()
        async with svc.lock:  # one command step at a time: the LLM budget and miners are shared
            try:
                return await svc.step(body)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e

    @app.post("/organic/audit")
    async def audit(req: Request):
        auth(req)
        try:
            return await svc.audit(await req.json())
        except (KeyError, ValueError, llm.LLMError) as e:
            raise HTTPException(400, str(e)[:300]) from e

    @app.post("/organic/mission/plan")
    async def mission_plan(req: Request):
        auth(req)
        try:
            return await svc.mission_plan(await req.json())
        except (KeyError, ValueError, llm.LLMError) as e:
            raise HTTPException(400, str(e)[:300]) from e

    @app.post("/organic/mission/report")
    async def mission_report(req: Request):
        auth(req)
        try:
            return await svc.mission_report(await req.json())
        except (KeyError, ValueError, llm.LLMError) as e:
            raise HTTPException(400, str(e)[:300]) from e

    @app.post("/organic/mission/check_photo")
    async def mission_check_photo(req: Request):
        auth(req)
        try:
            return await svc.mission_check_photo(await req.json())
        except (KeyError, ValueError, llm.LLMError) as e:
            raise HTTPException(400, str(e)[:300]) from e

    return app


def start_in_thread(validator: Any) -> threading.Thread | None:
    port = int(os.environ.get("ORGANIC_HTTP_PORT", "0") or 0)
    if port <= 0:
        return None
    if not (os.environ.get("ORGANIC_API_TOKEN") or "").strip():
        bt.logging.error("organic: ORGANIC_HTTP_PORT set but ORGANIC_API_TOKEN empty; not starting")
        return None

    def run() -> None:
        import uvicorn

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        svc = OrganicService(validator)
        svc.dendrite = bt.dendrite(wallet=validator.wallet)
        cfg = uvicorn.Config(_app(svc), host=os.environ.get("ORGANIC_HTTP_HOST", "0.0.0.0"), port=port,
                             log_level="warning", loop="asyncio")
        server = uvicorn.Server(cfg)
        try:
            loop.run_until_complete(svc.discover())
        except Exception as e:  # noqa: BLE001 - discovery is retried on the first step
            bt.logging.warning(f"organic: discovery failed: {e}")
        loop.run_until_complete(server.serve())

    t = threading.Thread(target=run, name="organic-http", daemon=True)
    t.start()
    bt.logging.info(f"organic: HTTP API on :{port} (protocol {PROTOCOL})")
    return t
