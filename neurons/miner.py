"""Drone planner subnet miner (protocol drone-planner-v3).

Live:  python neurons/miner.py --netuid <N> --subtensor.chain_endpoint ws://... --wallet.name miner --wallet.hotkey default \
           --axon.port 8191 [--axon.external_ip <ip> --axon.external_port 8191]
Dry:   python neurons/miner.py --dry.http_port 8099        (no chain: POST /solve, used by the dry-run validator)
       python neurons/miner.py --dry.strategies astar:8099,ignore_nofly:8100,direct:8101   (several, shared encoder)

The base miner answers with planner.solver.solve(): sentence-encoder grounding of the instruction
(all-MiniLM-L6-v2, CPU) + A* around buildings and no-fly zones. Replace `solve` with your own model to
compete: the validator only looks at the waypoints you return (and logs target_id).
"""

# no __future__ annotations: bt.Axon.attach needs real classes

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _arg(name: str) -> str | None:
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


if _arg("--dry.strategies"):  # e.g. "astar:8099,ignore_nofly:8100,direct:8101" (one process, shared encoder)
    from planner.dry import serve_miners

    serve_miners(_arg("--dry.strategies"))
    raise SystemExit(0)
if _arg("--dry.http_port"):
    from planner.dry import serve_miner

    serve_miner(int(_arg("--dry.http_port")))
    raise SystemExit(0)

import asyncio  # noqa: E402
import typing  # noqa: E402

import bittensor as bt  # noqa: E402

from planner import wire  # noqa: E402
from planner.solver import solve  # noqa: E402
from template.base.miner import BaseMinerNeuron  # noqa: E402
from template.protocol import PlannerSynapse  # noqa: E402

SOLVE_TIMEOUT_S = float(os.environ.get("PLANNER_SOLVE_TIMEOUT_S", "15"))


class Miner(BaseMinerNeuron):
    def __init__(self, config=None):
        super().__init__(config=config)
        self._lock = asyncio.Lock()
        try:  # warm the encoder so the first task is not slow
            from planner.grounding import Encoder

            Encoder.get()
        except Exception as e:  # noqa: BLE001
            bt.logging.warning(f"encoder warm-up failed: {e!r}")

    async def forward(self, synapse: PlannerSynapse) -> PlannerSynapse:
        t0 = time.time()
        try:
            payload = wire.payload_from_fields({k: getattr(synapse, k, None) for k in wire.REQUEST_FIELDS})
            async with self._lock:
                ans = await asyncio.wait_for(asyncio.to_thread(solve, payload), timeout=SOLVE_TIMEOUT_S)
            for k, v in wire.answer_fields(ans).items():
                setattr(synapse, k, v)
            bt.logging.info(f"task {synapse.task_id}: target {ans.get('target_id')} {ans.get('goal_type')}, "
                            f"{len(ans.get('waypoints') or [])} waypoints, {time.time() - t0:.2f}s")
        except Exception as e:  # noqa: BLE001
            synapse.miner_error = f"{type(e).__name__}: {e}"[:300]
            bt.logging.warning(f"task {synapse.task_id} failed: {synapse.miner_error}")
        return synapse

    async def blacklist(self, synapse: PlannerSynapse) -> typing.Tuple[bool, str]:
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            return True, "Missing dendrite or hotkey"
        hk = synapse.dendrite.hotkey
        if hk not in self.metagraph.hotkeys:
            if self.config.blacklist.allow_non_registered:
                return False, "Allowing un-registered hotkey"
            return True, "Unrecognized hotkey"
        uid = self.metagraph.hotkeys.index(hk)
        if self.config.blacklist.force_validator_permit and not self.metagraph.validator_permit[uid]:
            return True, "Non-validator hotkey"
        return False, "Hotkey recognized"

    async def priority(self, synapse: PlannerSynapse) -> float:
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            return 0.0
        try:
            return float(self.metagraph.S[self.metagraph.hotkeys.index(synapse.dendrite.hotkey)])
        except ValueError:
            return 0.0


if __name__ == "__main__":
    with Miner() as miner:
        while True:
            bt.logging.info(f"Miner running... {time.time()}")
            time.sleep(30)
