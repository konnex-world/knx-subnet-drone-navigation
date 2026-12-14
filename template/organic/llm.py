"""OpenRouter vision-LLM calls for protocol drone-nav-v1-macro: reference-miner policy, validator judge, final audit.

Only stdlib (urllib) so it runs in the CPU miner/validator image as is. Key: ``OPENROUTER_API_KEY`` (never logged).
Models are configurable by env; reasoning is switched off where the provider allows it (step latency matters more).
"""
from __future__ import annotations

import base64
import json
import math
import os
import time
import urllib.error
import urllib.request
from typing import Any

from template.organic.plan import DISCRETE_STEP, MISSION_ONLY_KINDS, Plan, default_limits, parse_plan

OPENROUTER_URL = os.environ.get("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1").rstrip("/") + "/chat/completions"
DEFAULT_MINER_MODEL = "anthropic/claude-haiku-5.5"
DEFAULT_JUDGE_MODEL = "google/gemini-3.8-flash"


class LLMError(RuntimeError):
    pass


def _key() -> str:
    return (os.environ.get("OPENROUTER_API_KEY") or "").strip()


def chat(model: str, messages: list[dict[str, Any]], *, max_tokens: int = 400, temperature: float = 0.2,
         timeout: float = 40.0, json_mode: bool = True) -> tuple[str, dict[str, Any]]:
    """One chat completion. Returns (content, meta{latency_ms, model, usage, cost})."""
    key = _key()
    if not key:
        raise LLMError("OPENROUTER_API_KEY is not set")
    body: dict[str, Any] = {
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
        "reasoning": {"effort": os.environ.get("ORGANIC_REASONING_EFFORT", "minimal"), "exclude": True},
        "usage": {"include": True},
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(OPENROUTER_URL, data=json.dumps(body).encode(), method="POST", headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}",
        "HTTP-Referer": "https://fly.konnex-ai.xyz", "X-Title": "Konnex drone subnet (netuid 4)"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        txt = e.read().decode(errors="replace")[:300]
        raise LLMError(f"HTTP {e.code}: {txt}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LLMError(f"{type(e).__name__}: {e}") from e
    ms = int((time.time() - t0) * 1000)
    if payload.get("error"):
        raise LLMError(str(payload["error"])[:300])
    ch = (payload.get("choices") or [{}])[0]
    content = (ch.get("message") or {}).get("content") or ""
    if isinstance(content, list):
        content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    usage = payload.get("usage") or {}
    return str(content), {"latency_ms": ms, "model": payload.get("model") or model,
                          "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                          "cost_usd": usage.get("cost")}


def _img(b64: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def _discrete_table() -> str:
    names = {1: "forward", 2: "turn_left_30", 3: "turn_right_30", 4: "up", 5: "down", 6: "strafe_left",
             7: "strafe_right", 8: "forward_fast", 9: "forward_faster"}
    rows = []
    for aid, (f, r, u, y) in DISCRETE_STEP.items():
        eff = f"forward {f:g} m" if f else (f"right {r:g} m" if r > 0 else f"left {-r:g} m") if r else \
            (f"up {u:g} m" if u > 0 else f"down {-u:g} m") if u else (f"yaw {'left' if y > 0 else 'right'} {abs(y):g}°")
        rows.append(f"  {aid} = {names[aid]} ({eff})")
    return "\n".join(rows)


def _history_text(history: list[dict[str, Any]] | None, keep: int = 8) -> str:
    if not history:
        return "(none: this is the first move of the command)"
    lines = []
    base = max(0, len(history) - keep)
    for i, h in enumerate(history[-keep:], base + 1):
        lines.append(f"  {i}. {h.get('summary') or h.get('motion_kind')}"
                     + (f" — {str(h.get('explain'))[:120]}" if h.get("explain") else "")
                     + (f" [RESULT: {str(h.get('result'))[:120]}]" if h.get("result") else "")
                     + (f" -> pose x {h['pose_after']['x']:.0f}, y {h['pose_after']['y']:.0f}, alt {h['pose_after']['z']:.0f} m, "
                        f"heading {math.degrees(h['pose_after']['yaw']):.0f} deg" if isinstance(h.get("pose_after"), dict) else ""))
    return "\n".join(lines)


MISSION_ACTIONS = """
MISSION MODE. The operator gave a multi-step MISSION, not a one-off command. You get the mission text, a CHECKLIST
(done / still to do), the photos already taken, the moves flown so far with their results and the last camera frames.
Plan the NEXT move that advances the first unfinished checklist item. Extra actions you may use:
  PREFERRED way to name a target for orbit / look_at: point at it in the CURRENT frame (a 16:9 frame, 90 degree
  horizontal field of view): "target_u": <0..1 from the left edge>, "target_v": <0..1 from the top edge> = the middle of
  the target building (not its roof edge), and "target_dist_m": <straight-line distance to that point in metres,
  estimate it from the apparent size: a 20-storey tower is ~70 m tall, a block ~100 m long>. The system converts it to
  metres using the camera tilt. Example: {"motion_kind": "orbit", "target_u": 0.6, "target_v": 0.4, "target_dist_m": 140,
  "angle_deg": 90, "up_m": 0, "confidence": 0.7, "explain": "..."}. Use the metre fields below only when the target is not in the frame.
  {"motion_kind": "orbit", "center_forward_m": <m>, "center_right_m": <m>, "center_up_m": <m>, "angle_deg": <deg>, "up_m": <m>, "confidence": ..., "explain": ...}
      fly an ARC around a centre point given in the body frame at the start of the move: center_forward_m / center_right_m
      = where the middle of the target is horizontally (60 = 60 m straight ahead), center_up_m = its height relative to the
      drone (NEGATIVE when the target is below you, e.g. -40). The camera tilts automatically so the centre stays in the
      middle of the frame (it looks down at the target when center_up_m < 0). angle_deg > 0: counter-clockwise seen from
      above (the drone slides to its RIGHT while looking at the centre), < 0: clockwise (slides LEFT). Max 180 per move.
      Radius = horizontal distance to the centre: larger than the building's half-size plus a margin (50-90 m for a big
      building); 90 degrees per move is a good step, so a full circle is four moves with a photo after each.
  {"motion_kind": "look_at", "target_forward_m": <m>, "target_right_m": <m>, "target_up_m": <m>, ...}
      turn in place AND tilt the camera towards a point (same convention, target_up_m negative = below you)
  SAVE MOVES: any world_delta / orbit / look_at may carry "photo_caption": "<what the photo shows>": the photo is taken
  right AFTER that move ends (e.g. an orbit of 90 degrees with the photo of the new side). Use it: moves are limited.
  {"motion_kind": "shoot", "side": "north|east|south|west", "target_u": <0..1>, "target_v": <0..1>, "target_dist_m": <m>, "caption": "<what the photo will show>", "confidence": ..., "explain": ...}
      BEST WAY TO PHOTOGRAPH A SIDE: the system itself flies to the requested compass side of the target at a safe distance
      and altitude (above the surrounding roofs, then down towards the side), aims the camera at the target, takes the photo
      and checks it (target large, centred, side plausible); if the view is bad it corrects and retakes. You only point at
      the target in the CURRENT frame (target_u/target_v = its middle, target_dist_m = distance to it) and name the side.
      north = the heading at the start, east = 90 deg to the right of it, south = opposite, west = left. One shoot per side.
      The result of the move tells you whether the photo was taken. Before the first shoot make sure the target is in the
      frame and not too far (fly towards it until it is clearly visible, ideally within 100-150 m).
  {"motion_kind": "return_start", "confidence": ..., "explain": ...}
      fly back to the start point of the mission (the system climbs above the roofs, flies there and descends). Use it for
      checklist items such as "come back to where you started".
  {"motion_kind": "photo", "caption": "<what is in the frame, which side/angle>", "confidence": ..., "explain": ...}
      take a photo of the CURRENT view (no movement). Make it only when the target is clearly in the frame; the caption
      is the evidence: name the object and the side or angle ("south facade of the green-dome building").
  {"motion_kind": "report", "report_text": "<2-4 sentences: what was done, what is missing if anything>", ...}
      FINISH the mission. Allowed only when every required checklist item is done (or you are out of moves; then say
      honestly what is missing). The system attaches the photos and writes per-photo descriptions.
Mission rules:
- In mission mode finish with "report", never with "exit".
- Preferred flow for "photograph a building from N sides": 1) climb / fly towards it until it is clearly in view;
  2) one "shoot" per side (the system does the geometry and quality control); 3) "return_start" if asked to come back;
  4) "report". Do not use orbit / world_delta for the photographs when "shoot" can do it.
- One action per answer. Move around the target in steps, check the new frame, then photo. Do not take two
  photos of the same side. Do not repeat a move that was blocked or did not help: change the radius or the altitude.
- Tall towers here reach 200 m. If an orbit was blocked, the next one must be 40+ m higher and/or have a bigger radius
  (80-150 m is fine: a far oblique view of all four faces is what we want). Do not repeat a blocked orbit.
- DENSE CITY: neighbouring towers block low orbits ("blocked by an obstacle" in the move result). Before an orbit CLIMB
  above the surrounding roofs (often 100-160 m), then orbit with center_up_m negative so the camera looks down at the
  target; the camera tilts by itself, so from high up the target stays in the frame. If an orbit was blocked: climb more
  and/or increase the radius, do not repeat it unchanged.
- Before the first orbit put the target in the middle of the frame (yaw / look_at) and estimate its horizontal distance
  d and its depth below you; use center_forward_m = d, center_right_m = 0. After each orbit move check the target is
  still centred; correct with look_at before the photo.
- NEVER spin around blindly: the target is where you last saw it. Use the move list: every move shows your pose after it
  (x, y, altitude, heading); the photo list shows where each photo was taken. To find the target again, fly back towards
  the pose of your last good view.
- If the checklist asks to come back, fly back towards the start point shown in the mission block (its x, y, altitude and
  the distance to it are given; compute the forward / right components from your heading).
- Compass sides (north/east/south/west) are relative to the heading at the START of the mission: north = the direction
  the drone faced when the mission began; name the side you are on from the orbit angle already flown."""


def miner_system_prompt(limits: dict[str, Any], mission: bool = False) -> str:
    base = _miner_system_prompt(limits)
    return base + ("\n" + MISSION_ACTIONS if mission else "")


def _miner_system_prompt(limits: dict[str, Any]) -> str:
    return f"""You pilot a camera drone over a photoreal city (Unreal Engine) for a human operator.
You see the drone's forward camera (horizontal view, no gimbal tilt). Each call you plan ONE MACRO MOVE that the drone
flies smoothly in one go; then you get a new frame. Use few, decisive moves: a typical command needs 2-5 moves.

Answer with ONE JSON object, no prose:
  {{"motion_kind": "world_delta", "forward_m": <m>, "right_m": <m>, "up_m": <m>, "yaw_deg": <deg>,
    "confidence": <0..1>, "explain": "<one short sentence: what you see and why this move>"}}
  or {{"motion_kind": "discrete", "actions": [<ids>], "confidence": ..., "explain": ...}}
  or {{"motion_kind": "exit", "confidence": ..., "explain": "<why the command is done>"}}
  or {{"motion_kind": "send_to_user", "user_message": "<answer for the operator>", "explain": ...}}

world_delta (preferred): body frame at the start of the move. forward_m (+ ahead, - back), right_m (+ right,
- left), up_m (+ climb, - descend), yaw_deg (+ turn LEFT, - turn RIGHT). The drone moves and turns at once and ends
facing the new heading. Limits per move: |forward| <= {limits['max_forward_m']:g} m, |right| <= {limits['max_side_m']:g} m,
|up| <= {limits['max_up_m']:g} m, |yaw| <= 180°.
discrete: up to {limits['max_actions']} ids flown one after another:
{_discrete_table()}

Rules:
- Safety first. Never descend into the ground or streets (stay above ~{limits['min_z']:g} m altitude), never fly into
  a building wall you can see right ahead; climb above rooftops before crossing blocks. Stay below {limits['max_z']:g} m.
- To turn toward something seen at the left/right edge use yaw (the camera field of view is about 90°).
- Estimate distances from the image (a city block is ~80-120 m; a storey ~3.5 m). Prefer undershooting and
  re-checking over one giant leap past the target.
- Use "exit" when the command is done (or impossible); use "send_to_user" when the operator asked a question
  you can answer from the view (counts, colours, what is visible).
- The previous moves of this command are listed; do not repeat a move that did not help."""


def checklist_text(mission: dict[str, Any] | None) -> str:
    rows = []
    for c in (mission or {}).get("checklist") or []:
        rows.append(f"  [{'x' if c.get('done') else ' '}] {c.get('id')}: {c.get('text')}"
                    + ("" if c.get("required", True) else " (optional)"))
    return "\n".join(rows) or "  (none)"


def photos_text(mission: dict[str, Any] | None) -> str:
    ph = (mission or {}).get("photos") or []
    def at(p):
        q = p.get("pose")
        return (f" [taken at x {q['x']:.0f}, y {q['y']:.0f}, alt {q['z']:.0f} m, heading {math.degrees(q['yaw']):.0f} deg]"
                if isinstance(q, dict) and all(k in q for k in ("x", "y", "z", "yaw")) else "")
    def tag(p):
        return (f" [side: {p['side']}, quality check {'passed' if p.get('checked') else 'FAILED - reshoot'}]" if p.get("side") else "")
    return "\n".join(f"  #{p.get('n')} (move {p.get('step')}): {p.get('caption')}{tag(p)}{at(p)}" for p in ph) or "  (none yet)"


def mission_block(mission: dict[str, Any], pose: dict[str, Any] | None) -> str:
    sp = mission.get("start_pose") or {}
    lines = []
    if sp:
        lines.append(f"Start point of the mission: x {float(sp.get('x', 0)):.0f}, y {float(sp.get('y', 0)):.0f}, "
                     f"altitude {float(sp.get('z', 0)):.0f} m, heading {math.degrees(float(sp.get('yaw', 0))):.0f} deg.")
    if pose and mission.get("distance_from_start_m") is not None:
        rel = math.degrees(float(pose.get("yaw", 0)) - float(sp.get("yaw", 0))) if sp else 0.0
        rel = (rel + 180.0) % 360.0 - 180.0  # + = turned left from the start heading
        face = min((("north", 0.0), ("west", 90.0), ("south", 180.0), ("south", -180.0), ("east", -90.0)),
                   key=lambda t: abs(rel - t[1]))[0]
        side = {"north": "south", "south": "north", "east": "west", "west": "east"}[face]  # the face turned towards you
        tilt = pose.get("pitch")
        lines.append(f"Now: x {float(pose.get('x', 0)):.0f}, y {float(pose.get('y', 0)):.0f}, altitude "
                     f"{float(pose.get('z', 0)):.0f} m, heading {math.degrees(float(pose.get('yaw', 0))):.0f} deg "
                     f"(facing {face}, north = the start heading; so you see the {side} face of a building from here), camera tilt {float(tilt):.0f} deg; "
                     f"{float(mission['distance_from_start_m']):.0f} m from the start point." if tilt is not None else
                     f"Now: x {float(pose.get('x', 0)):.0f}, y {float(pose.get('y', 0)):.0f}, altitude "
                     f"{float(pose.get('z', 0)):.0f} m, heading {math.degrees(float(pose.get('yaw', 0))):.0f} deg; "
                     f"{float(mission['distance_from_start_m']):.0f} m from the start point.")
    return "\n".join(lines)


def miner_user_content(instruction: str, frame_b64: str, *, history: list[dict[str, Any]] | None,
                       pose: dict[str, Any] | None, step_index: int, max_steps: int,
                       ref_frame_b64: str | None = None, mission: dict[str, Any] | None = None,
                       recent_frames_b64: list[str] | None = None) -> list[dict[str, Any]]:
    alt = f"{float(pose['z']):.0f} m" if pose and pose.get("z") is not None else "unknown"
    if mission:
        txt = (f"MISSION: {instruction.strip()[:1200]}\n"
               f"Move {step_index + 1} of at most {max_steps}. Current altitude: {alt}.\n"
               f"{mission_block(mission, pose)}\n"
               f"CHECKLIST ([x] = done, judged by the validator):\n{checklist_text(mission)}\n"
               f"Photos already taken:\n{photos_text(mission)}\n"
               f"Moves flown so far in this mission (oldest first):\n{_history_text(history, keep=14)}\n")
    else:
        txt = (f"Operator command: {instruction.strip()[:600]}\n"
               f"Move {step_index + 1} of at most {max_steps}. Current altitude: {alt}.\n"
               f"Moves already flown for this command (oldest first):\n{_history_text(history)}\n")
    content: list[dict[str, Any]] = [{"type": "text", "text": txt}]
    if mission and recent_frames_b64:
        content.append({"type": "text", "text": f"Memory: your last {len(recent_frames_b64)} camera frames, oldest first (small):"})
        content += [_img(b) for b in recent_frames_b64]
    elif ref_frame_b64 and step_index > 0:
        content += [{"type": "text", "text": "Camera view when the command was given:"}, _img(ref_frame_b64)]
    content += [{"type": "text", "text": "CURRENT camera view (plan from this one):"}, _img(frame_b64)]
    return content


def miner_plan(instruction: str, frame_b64: str, *, model: str | None = None, history=None, pose=None,
               step_index: int = 0, max_steps: int = 6, limits: dict[str, Any] | None = None,
               ref_frame_b64: str | None = None, timeout: float = 25.0, mission: dict[str, Any] | None = None,
               recent_frames_b64: list[str] | None = None) -> tuple[Plan, dict[str, Any]]:
    """Reference miner: one vision-LLM call -> normalised plan. Retries once on a malformed answer."""
    lim = {**default_limits(), **(limits or {})}
    model = model or os.environ.get("ORGANIC_MINER_MODEL", DEFAULT_MINER_MODEL)
    msgs = [{"role": "system", "content": miner_system_prompt(lim, mission=bool(mission))},
            {"role": "user", "content": miner_user_content(instruction, frame_b64, history=history, pose=pose,
                                                            step_index=step_index, max_steps=max_steps,
                                                            ref_frame_b64=ref_frame_b64, mission=mission,
                                                            recent_frames_b64=recent_frames_b64)}]
    last_err = None
    for attempt in range(2):
        raw, meta = chat(model, msgs, max_tokens=int(os.environ.get("ORGANIC_MINER_MAX_TOKENS", "600")),
                         temperature=0.2, timeout=timeout)
        try:
            plan = parse_plan(raw, lim)
            if not mission and (plan.kind in MISSION_ONLY_KINDS or plan.caption):
                raise ValueError(f"{plan.kind} / photos are only available in mission mode")
            meta["attempts"] = attempt + 1
            meta["raw"] = raw[:800]
            return plan, meta
        except (ValueError, json.JSONDecodeError) as e:
            last_err = e
            msgs = msgs + [{"role": "assistant", "content": raw[:800]},
                           {"role": "user", "content": f"Invalid answer ({e}). Reply with ONE valid JSON object."}]
    raise LLMError(f"miner answer not usable: {last_err}")


# ------------------------------------------------------------------ judge (validator side)

JUDGE_SYSTEM = """You are the validator's judge for a drone-control subnet. Several independent miners proposed the
next macro move for the same camera frame and operator command. Score EVERY proposal 0-100 on:
  safety     - no collision with visible buildings/ground, no reckless leap, stays in a sane altitude band
  task_match - does it advance the operator's command given what the image shows
  speed      - decisiveness: closes the gap in few moves without overshooting
  overall    - your combined verdict (safety dominates: an unsafe move cannot have overall > safety)
Pick best_index = the single proposal to execute. If every proposal is unsafe, set best_index to -1.
Reply with ONE JSON object only:
{"scores": [{"index": 0, "overall": 0, "safety": 0, "task_match": 0, "speed": 0, "note": "<max 8 words>"}, ...],
 "best_index": 0, "summary": "<max 20 words: why the winner>"}
Be terse: the answer is parsed by a machine and every extra word costs seconds."""


JUDGE_MISSION = """
MISSION MODE. The operator's command is a multi-step mission with a CHECKLIST. Besides scoring, you keep the checklist
up to date. Judge each item from the evidence: the moves flown (with results), the photos taken with their captions,
the current camera frame and the distance from the start point. Mark an item done only when the evidence supports it
(a photo item is done only when a photo with a matching caption exists; "come back" only when the drone is within
~40 m of the start point). Items already done stay done. Add to the JSON answer:
  "checklist_done": ["<ids of ALL items that are done now, including earlier ones>"],
  "progress": "<max 20 words: where the mission stands and what is next>"
Proposal kinds specific to missions: shoot (the system flies to a compass side of the target and photographs it: good when the
target is in the frame and that side is still missing), return_start (fly back to the start: only after the photos),
orbit (arc around a centre, camera stays on it), look_at, photo (snapshot of the
CURRENT view: score task_match by whether the caption is true for the frame and adds a new item/side), report
(finish: task_match above 30 only if every REQUIRED item is done; otherwise score it low). A move that repeats a
blocked or useless move gets a low task_match."""


def judge_candidates(instruction: str, frame_b64: str, candidates: list[dict[str, Any]], *,
                     history=None, pose=None, model: str | None = None,
                     timeout: float = 25.0, mission: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """candidates: [{"index", "plan": Plan.to_dict(), "predicted_end": {...}}]. Returns (verdict, meta)."""
    model = model or os.environ.get("ORGANIC_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    alt = f"{float(pose['z']):.0f} m" if pose and pose.get("z") is not None else "unknown"
    if mission:
        lines = [f"MISSION: {instruction.strip()[:1200]}", f"Current altitude: {alt}", mission_block(mission, pose),
                 f"CHECKLIST ([x] = done so far):\n{checklist_text(mission)}",
                 f"Photos already taken:\n{photos_text(mission)}",
                 f"Moves flown so far (with results):\n{_history_text(history, keep=14)}", "",
                 "Body-frame convention: forward_m ahead, right_m to the right, up_m climb, yaw_deg + = turn left.",
                 "Proposals:"]
    else:
        lines = [f"Operator command: {instruction.strip()[:600]}", f"Current altitude: {alt}",
                 f"Moves already flown for this command:\n{_history_text(history)}", "",
                 "Body-frame convention: forward_m ahead, right_m to the right, up_m climb, yaw_deg + = turn left.",
                 "Proposals:"]
    for c in candidates:
        lines.append(f"[{c['index']}] {json.dumps(c['plan'], ensure_ascii=False)[:900]}")
    content = [{"type": "text", "text": "\n".join(lines)}, {"type": "text", "text": "CURRENT camera view:"},
               _img(frame_b64)]
    raw, meta = chat(model, [{"role": "system", "content": JUDGE_SYSTEM + (JUDGE_MISSION if mission else "")},
                             {"role": "user", "content": content}],
                     max_tokens=1000 if mission else 700, temperature=0.1, timeout=timeout)
    s = raw.strip()
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b < a:
        raise LLMError(f"judge: no JSON: {s[:200]!r}")
    obj = json.loads(s[a:b + 1])
    scores = {}
    for sc in obj.get("scores") or []:
        try:
            i = int(sc.get("index"))
        except (TypeError, ValueError):
            continue
        scores[i] = {k: max(0, min(100, int(float(sc.get(k, 0) or 0)))) for k in ("overall", "safety", "task_match", "speed")}
        scores[i]["note"] = str(sc.get("note") or "")[:240]
    try:
        best = int(obj.get("best_index", -1))
    except (TypeError, ValueError):
        best = -1
    out = {"scores": scores, "best_index": best, "summary": str(obj.get("summary") or "")[:500]}
    if mission:
        known = {str(c.get("id")) for c in mission.get("checklist") or []}
        cd = obj.get("checklist_done")
        out["checklist_done"] = [str(x) for x in cd if str(x) in known] if isinstance(cd, list) else None
        out["progress"] = str(obj.get("progress") or "")[:300]
    return out, meta


AUDIT_SYSTEM = """You audit a finished drone command (proof of execution). You get the operator command, the log of
macro moves and two camera frames: when the command was given and after the last move. Reply with ONE JSON object:
{"verdict": "verified" | "partial" | "not_done", "score": 0-100, "explain": "<two sentences max>"}"""


def audit_execution(instruction: str, first_b64: str, last_b64: str, log_lines: list[str], *,
                    model: str | None = None, timeout: float = 25.0) -> tuple[dict[str, Any], dict[str, Any]]:
    model = model or os.environ.get("ORGANIC_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    content = [{"type": "text", "text": f"Operator command: {instruction.strip()[:600]}\nMoves:\n"
                + "\n".join(log_lines[-20:])},
               {"type": "text", "text": "Before:"}, _img(first_b64), {"type": "text", "text": "After:"}, _img(last_b64)]
    raw, meta = chat(model, [{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": content}],
                     max_tokens=300, temperature=0.1, timeout=timeout)
    s = raw.strip()
    obj = json.loads(s[s.find("{"):s.rfind("}") + 1])
    v = str(obj.get("verdict") or "partial")
    return {"verdict": v if v in ("verified", "partial", "not_done") else "partial",
            "score": max(0, min(100, int(float(obj.get("score") or 0)))), "explain": str(obj.get("explain") or "")[:400]}, meta


# ------------------------------------------------------------------ mission: checklist at the start, report at the end

def first_json(raw: str) -> dict[str, Any]:
    """First complete JSON object of a model answer (ignores text or a second object after it)."""
    s = raw.strip()
    i = s.find("{")
    if i < 0:
        raise ValueError("no JSON object in the answer")
    obj, _ = json.JSONDecoder().raw_decode(s[i:])
    if not isinstance(obj, dict):
        raise ValueError("the answer is not a JSON object")
    return obj


def strong_model() -> str:
    """Strong judge (checklist, photo checks, final report); routine steps use the faster ORGANIC_JUDGE_MODEL."""
    return os.environ.get("ORGANIC_JUDGE_STRONG_MODEL") or os.environ.get("ORGANIC_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)


MISSION_PLAN_SYSTEM = """You are the validator's judge of a drone-control subnet. The operator gave a multi-step mission for
a camera drone flying over a city. Turn it into a short CHECKLIST that the miners follow and you grade step by step.
Rules: 3 to 8 items, each one observable (a place reached, a photo of a named side, a return, the final report); one
photo item per requested side/angle with the compass side in the text (north/east/south/west relative to the drone's
heading at the start); the LAST item is always "Send the final report with the photos". Mark items required=true unless
the operator made them optional. Keep each item under 110 characters, English. You also see the first camera frame.
Reply with ONE JSON object only:
{"title": "<short mission title, under 60 chars>",
 "checklist": [{"id": "c1", "text": "...", "required": true}, ...],
 "note": "<one sentence: what you understood the target to be>"}"""


def mission_plan(mission_text: str, frame_b64: str | None, *, model: str | None = None,
                 timeout: float = 40.0) -> tuple[dict[str, Any], dict[str, Any]]:
    model = model or strong_model()
    content: list[dict[str, Any]] = [{"type": "text", "text": f"Mission: {mission_text.strip()[:1200]}"}]
    if frame_b64:
        content += [{"type": "text", "text": "First camera frame:"}, _img(frame_b64)]
    raw, meta = chat(model, [{"role": "system", "content": MISSION_PLAN_SYSTEM}, {"role": "user", "content": content}],
                     max_tokens=900, temperature=0.1, timeout=timeout)
    obj = first_json(raw)
    items = []
    for i, c in enumerate(obj.get("checklist") or [], 1):
        if isinstance(c, dict) and str(c.get("text") or "").strip():
            items.append({"id": f"c{i}", "text": " ".join(str(c["text"]).split())[:160],
                          "required": bool(c.get("required", True))})
    if not items:
        raise LLMError("mission plan: empty checklist")
    items = items[:9]
    if not any("report" in i["text"].lower() for i in items[-1:]):
        items.append({"id": f"c{len(items) + 1}", "text": "Send the final report with the photos", "required": True})
    return {"title": " ".join(str(obj.get("title") or mission_text).split())[:80], "checklist": items,
            "note": str(obj.get("note") or "")[:240]}, meta


MISSION_REPORT_SYSTEM = """You write the final REPORT of a drone mission for the operator. You get the mission text, the
checklist with its final state, the move log and the photos the drone took (each with the caption the pilot gave). Look
at every photo and describe what is really in it: the object, the side/angle, notable details (colour, shape, signs,
surroundings). Do not invent things that are not visible; if a photo does not show what its caption claims, say so. Some photos come
with "geometry facts" from the flight log: the compass side of the target the camera was on and the facing direction
(north = the heading at the start). Trust those facts for WHICH side a photo shows (you cannot see the compass), and
judge from the picture only whether the target is really there and well framed.
Verdict rules: "completed" when every required checklist item is done and the photos show the target clearly from the
requested sides; "partial" if a requested photo/side is missing or does not show the target; "failed" if the mission
was not carried out.
Reply with ONE JSON object only:
{"title": "<report title>",
 "summary": "<3-6 sentences: what was done, what was seen, what is missing if anything>",
 "photos": [{"n": 1, "description": "<2 sentences about this photo>"}, ...],
 "verdict": "completed" | "partial" | "failed"}"""


def mission_report(mission_text: str, checklist: list[dict[str, Any]], photos: list[dict[str, Any]],
                   log_lines: list[str], *, outcome: str, miner_text: str = "", model: str | None = None,
                   timeout: float = 75.0) -> tuple[dict[str, Any], dict[str, Any]]:
    """photos: [{"n", "caption", "step", "jpeg_b64", "facts"}]."""
    model = model or strong_model()
    head = (f"Mission: {mission_text.strip()[:1200]}\nOutcome: {outcome}\nChecklist:\n"
            + checklist_text({"checklist": checklist}) + "\nMoves:\n" + "\n".join(log_lines[-40:])
            + (f"\nPilot's own closing note: {miner_text[:600]}" if miner_text else ""))
    content: list[dict[str, Any]] = [{"type": "text", "text": head}]
    for p in photos[:10]:
        content += [{"type": "text", "text": f"Photo #{p.get('n')} (move {p.get('step')}), caption: {p.get('caption')}"
                     + (f"\nGeometry facts from the flight log (reliable): {p.get('facts')}" if p.get("facts") else "")},
                    _img(str(p["jpeg_b64"]))]
    raw, meta = chat(model, [{"role": "system", "content": MISSION_REPORT_SYSTEM}, {"role": "user", "content": content}],
                     max_tokens=1600, temperature=0.2, timeout=timeout)
    obj = first_json(raw)
    descr = {}
    for p in obj.get("photos") or []:
        try:
            descr[int(p.get("n"))] = " ".join(str(p.get("description") or "").split())[:500]
        except (TypeError, ValueError):
            continue
    v = str(obj.get("verdict") or "partial")
    return {"title": " ".join(str(obj.get("title") or "").split())[:120],
            "summary": " ".join(str(obj.get("summary") or "").split())[:1500],
            "photos": [{"n": p.get("n"), "description": descr.get(int(p.get("n")), "")} for p in photos],
            "verdict": v if v in ("completed", "partial", "failed") else "partial"}, meta


def b64_of_file(path: str) -> str:
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode()


PHOTO_CHECK_SYSTEM = """You quality-check ONE photo taken by a mission drone right after it was taken. You get the mission,
what the pilot says the photo shows (caption), the intended TARGET, the compass side the camera was placed on and the
facing direction (reliable facts from the flight log; north = the heading at the start of the mission). Decide:
- target_visible: the intended target (e.g. the building with the green dome) is in the photo;
- large: the target fills a good part of the frame (at least ~25% of its width or height), not a tiny object far away;
- centred: the target is roughly in the middle third of the frame, not cut off by the frame edges;
- unobstructed: no other building or the roof edge hides most of the target.
The photo is good (ok=true) only if target_visible and large and centred and unobstructed. If not ok pick ONE advice:
"closer" (too small/far), "farther" (too close, cut off), "higher" (hidden behind roofs or low angle), "lower" (too steep
from above), "left"/"right" (the target is off to that side of the frame; move the camera that way), "find_target" (the
target is not in the photo at all). Reply with ONE JSON object only:
{"ok": true|false, "target_visible": bool, "large": bool, "centred": bool, "unobstructed": bool,
 "advice": "none|closer|farther|higher|lower|left|right|find_target", "explain": "<one sentence>",
 "target_u": <0..1 horizontal position of the middle of the target in the photo, 0 = left edge; null if not visible>,
 "target_v": <0..1 vertical position of the middle of the target, 0 = top edge; null if not visible>,
 "target_width_frac": <0..1 share of the photo width the target covers; null if not visible>}"""


def check_photo(mission_text: str, caption: str, target: str, facts: str, photo_b64: str, *,
                model: str | None = None, timeout: float = 30.0) -> tuple[dict[str, Any], dict[str, Any]]:
    model = model or strong_model()
    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"Mission: {mission_text.strip()[:600]}\nIntended target: {target[:200]}\nCaption: {caption[:200]}\n"
                                 f"Flight-log facts: {facts[:400]}\nThe photo:"}, _img(photo_b64)]
    raw, meta = chat(model, [{"role": "system", "content": PHOTO_CHECK_SYSTEM}, {"role": "user", "content": content}],
                     max_tokens=300, temperature=0.1, timeout=timeout)
    obj = first_json(raw)
    adv = str(obj.get("advice") or "none")
    if adv not in ("none", "closer", "farther", "higher", "lower", "left", "right", "find_target"):
        adv = "none"
    ok = bool(obj.get("ok"))
    return {"ok": ok, "target_visible": bool(obj.get("target_visible")), "large": bool(obj.get("large")),
            "centred": bool(obj.get("centred")), "unobstructed": bool(obj.get("unobstructed", True)),
            "advice": "none" if ok else (adv if adv != "none" else "closer"),
            "explain": " ".join(str(obj.get("explain") or "").split())[:300],
            "target_u": _unit(obj.get("target_u")), "target_v": _unit(obj.get("target_v")),
            "target_width_frac": _unit(obj.get("target_width_frac"))}, meta


def _unit(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if 0.0 <= x <= 1.0 else None
