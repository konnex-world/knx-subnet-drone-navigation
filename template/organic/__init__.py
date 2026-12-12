"""Organic (user-driven) drone control for netuid 4 — protocol drone-nav-v1-macro (konnex/048).

A user types a command on fly.konnex-ai.xyz; the knx-fly orchestrator grabs the camera frame of the live UE drone and
asks our validator (HTTP, behind nginx :30443) for one *macro move*. The validator queries every miner that serves
``DroneMacroSynapse`` with the frame + command + history, checks each plan against hard safety rules, lets an LLM judge
score the survivors (overall / safety / task match / speed) and returns the winner. The drone flies the whole plan
smoothly, then the next frame is sent — 3..6 requests per command instead of one inference per 3 m step.

Modules:
- ``plan``   — plan schema of a miner answer, normalisation, clamps, pose prediction, hard safety checks
- ``llm``    — OpenRouter chat client, reference-miner policy prompt, judge prompt, final execution audit
- ``server`` — the validator's organic HTTP API (runs in a thread next to the v2 rounds; weights untouched)
"""
