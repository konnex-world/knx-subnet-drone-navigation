"""OpenRouter vision-LLM calls for protocol drone-nav-v1-macro: reference-miner policy, validator judge, final audit.

Only stdlib (urllib) so it runs in the CPU miner/validator image as is. Key: ``OPENROUTER_API_KEY`` (never logged).
Models are configurable by env; reasoning is switched off where the provider allows it (step latency matters more).
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from template.organic.plan import DISCRETE_STEP, Plan, default_limits, parse_plan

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


def _history_text(history: list[dict[str, Any]] | None) -> str:
    if not history:
        return "(none: this is the first move of the command)"
    lines = []
    for i, h in enumerate(history[-8:], 1):
        lines.append(f"  {i}. {h.get('summary') or h.get('motion_kind')}"
                     + (f" — {str(h.get('explain'))[:120]}" if h.get("explain") else "")
                     + (f" [RESULT: {str(h.get('result'))[:120]}]" if h.get("result") else ""))
    return "\n".join(lines)


def miner_system_prompt(limits: dict[str, Any]) -> str:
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


def miner_user_content(instruction: str, frame_b64: str, *, history: list[dict[str, Any]] | None,
                       pose: dict[str, Any] | None, step_index: int, max_steps: int,
                       ref_frame_b64: str | None = None) -> list[dict[str, Any]]:
    alt = f"{float(pose['z']):.0f} m" if pose and pose.get("z") is not None else "unknown"
    txt = (f"Operator command: {instruction.strip()[:600]}\n"
           f"Move {step_index + 1} of at most {max_steps}. Current altitude: {alt}.\n"
           f"Moves already flown for this command (oldest first):\n{_history_text(history)}\n")
    content: list[dict[str, Any]] = [{"type": "text", "text": txt}]
    if ref_frame_b64 and step_index > 0:
        content += [{"type": "text", "text": "Camera view when the command was given:"}, _img(ref_frame_b64)]
    content += [{"type": "text", "text": "CURRENT camera view (plan from this one):"}, _img(frame_b64)]
    return content


def miner_plan(instruction: str, frame_b64: str, *, model: str | None = None, history=None, pose=None,
               step_index: int = 0, max_steps: int = 6, limits: dict[str, Any] | None = None,
               ref_frame_b64: str | None = None, timeout: float = 25.0) -> tuple[Plan, dict[str, Any]]:
    """Reference miner: one vision-LLM call -> normalised plan. Retries once on a malformed answer."""
    lim = {**default_limits(), **(limits or {})}
    model = model or os.environ.get("ORGANIC_MINER_MODEL", DEFAULT_MINER_MODEL)
    msgs = [{"role": "system", "content": miner_system_prompt(lim)},
            {"role": "user", "content": miner_user_content(instruction, frame_b64, history=history, pose=pose,
                                                            step_index=step_index, max_steps=max_steps,
                                                            ref_frame_b64=ref_frame_b64)}]
    last_err = None
    for attempt in range(2):
        raw, meta = chat(model, msgs, max_tokens=int(os.environ.get("ORGANIC_MINER_MAX_TOKENS", "600")),
                         temperature=0.2, timeout=timeout)
        try:
            plan = parse_plan(raw, lim)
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
{"scores": [{"index": 0, "overall": 0, "safety": 0, "task_match": 0, "speed": 0, "note": "<short>"}, ...],
 "best_index": 0, "summary": "<one or two sentences: why the winner>"}"""


def judge_candidates(instruction: str, frame_b64: str, candidates: list[dict[str, Any]], *,
                     history=None, pose=None, model: str | None = None,
                     timeout: float = 25.0) -> tuple[dict[str, Any], dict[str, Any]]:
    """candidates: [{"index", "plan": Plan.to_dict(), "predicted_end": {...}}]. Returns (verdict, meta)."""
    model = model or os.environ.get("ORGANIC_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    alt = f"{float(pose['z']):.0f} m" if pose and pose.get("z") is not None else "unknown"
    lines = [f"Operator command: {instruction.strip()[:600]}", f"Current altitude: {alt}",
             f"Moves already flown for this command:\n{_history_text(history)}", "",
             "Body-frame convention: forward_m ahead, right_m to the right, up_m climb, yaw_deg + = turn left.",
             "Proposals:"]
    for c in candidates:
        lines.append(f"[{c['index']}] {json.dumps(c['plan'], ensure_ascii=False)[:900]}")
    content = [{"type": "text", "text": "\n".join(lines)}, {"type": "text", "text": "CURRENT camera view:"},
               _img(frame_b64)]
    raw, meta = chat(model, [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": content}],
                     max_tokens=700, temperature=0.1, timeout=timeout)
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
    return {"scores": scores, "best_index": best, "summary": str(obj.get("summary") or "")[:500]}, meta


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


def b64_of_file(path: str) -> str:
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode()
