"""Validator round, protocol drone-planner-v3 (live, on chain)."""

from __future__ import annotations

import asyncio
import random
import time
import typing

import bittensor as bt
import numpy as np

from planner import PROTOCOL, journal, wire
from planner.rounds import make_round, score_answer
from template.protocol import PlannerSynapse
from template.utils.uids import get_random_uids


_BIND_LOCAL_AXON_IPS = frozenset({"0.0.0.0", "::", "[::]"})


def _axons_for_dendrite(self, uids):
    """Miners on the validator's own host: bittensor maps an axon with the validator's public IP
    to 0.0.0.0:port, which inside a container is the container itself. Route those (and 0.0.0.0 axons)
    to PLANNER_MINER_AXON_HOST (e.g. host.docker.internal) instead."""
    import copy
    import os
    fallback = (os.environ.get("PLANNER_MINER_AXON_HOST") or "").strip()
    ext_ip = str(getattr(self.dendrite, "external_ip", "") or "").strip()
    out = []
    for u in uids:
        ax = self.metagraph.axons[u]
        ip = str(getattr(ax, "ip", "") or "").strip()
        if fallback and (ip in _BIND_LOCAL_AXON_IPS or (ext_ip and ip == ext_ip)):
            ax = copy.copy(ax)
            ax.ip = fallback
        out.append(ax)
    return out


def _answer(resp: typing.Any) -> tuple[dict[str, typing.Any] | None, str]:
    code = getattr(getattr(resp, "dendrite", None), "status_code", None)
    if code is not None and int(code) != 200:
        return None, f"status_{code}"
    fields = {k: getattr(resp, k, None) for k in wire.ANSWER_FIELDS}
    if fields.get("waypoints") is None and not fields.get("miner_error"):
        return None, "empty"
    return wire.answer_from_fields(fields), "ok"


def snapshot(self) -> dict[str, typing.Any]:
    out: dict[str, typing.Any] = {"mode": "live", "protocol": PROTOCOL}
    try:
        mg = self.metagraph
        uid = int(self.uid)
        n = int(mg.n.item())
        s = float(np.sum(self.scores)) or 1.0
        board = sorted(((i, float(self.scores[i])) for i in range(min(n, len(self.scores))) if self.scores[i] > 0),
                       key=lambda x: -x[1])[:64]
        out.update({
            "netuid": int(self.config.netuid), "uid": uid, "hotkey": str(self.wallet.hotkey.ss58_address),
            "block": int(self.block), "metagraph_n": n,
            "serving_axons": int(sum(1 for a in mg.axons if a.is_serving)),
            "validator_permit": bool(mg.validator_permit[uid]), "stake": float(mg.S[uid]),
            "last_update": int(mg.last_update[uid]), "step": int(self.step),
            "leaderboard": [{"uid": i, "hotkey": mg.hotkeys[i], "ema": round(v, 4), "weight": round(v / s, 4)}
                            for i, v in board],
        })
    except Exception as e:  # noqa: BLE001
        out["snapshot_error"] = repr(e)
    return out


async def forward(self) -> None:
    t0 = time.time()
    seed = random.randint(1, 2**31 - 1)
    rnd = make_round(seed, self.pool)
    miner_uids = get_random_uids(self, k=self.config.neuron.sample_size)
    uids = [int(u) for u in miner_uids]
    syn = PlannerSynapse(**wire.request_fields(rnd.public()))
    responses = await self.dendrite(axons=_axons_for_dendrite(self, uids), synapse=syn,
                                    deserialize=False, timeout=self.config.neuron.timeout) if uids else []
    entries, rewards = [], []
    for i, (uid, resp) in enumerate(zip(uids, responses)):
        ans, status = _answer(resp)
        res = score_answer(rnd, ans, i)
        rewards.append(res["score"])
        entries.append({
            "uid": uid, "hotkey": self.metagraph.hotkeys[uid], "status": status,
            "latency_s": getattr(getattr(resp, "dendrite", None), "process_time", None),
            "answer": {k: (ans or {}).get(k) for k in ("target_id", "goal_type", "model", "confidence", "waypoints")},
            "result": res,
        })
    if uids:
        self.update_scores(np.array(rewards, dtype=np.float32), uids)
    validator = {"uid": int(self.uid), "hotkey": str(self.wallet.hotkey.ss58_address)}
    journal.write_round(journal.round_detail(rnd, entries, "live", int(self.config.netuid), validator, self.pool_meta))
    snap = snapshot(self)
    snap.update(rounds_total=getattr(self, "rounds_total", 0) + 1, last_round=rnd.round_id,
                interval_s=self.config.neuron.forward_sleep, districts=sorted(self.pool))
    self.rounds_total = snap["rounds_total"]
    journal.write_snapshot(snap)
    bt.logging.info(f"round {rnd.round_id} {rnd.district or 'procedural'} miners={len(uids)} "
                    f"best={max(rewards, default=0):.3f} in {time.time() - t0:.1f}s | {rnd.instruction}")
    await asyncio.sleep(max(1.0, float(self.config.neuron.forward_sleep) - (time.time() - t0)))
