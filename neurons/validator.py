"""Drone planner subnet validator (protocol drone-planner-v3).

Live:  python neurons/validator.py --netuid <N> --subtensor.chain_endpoint ws://... --wallet.name validator \
           --wallet.hotkey default --neuron.forward_sleep 300 --neuron.timeout 20
Dry:   python neurons/validator.py --dry.miners base=http://planner-miner-dry:8099,nofly=http://... \
           [--dry.interval 120] [--dry.rounds N]          (no chain, no keys; journals rounds as mode "dry")

Each round: a district (OpenStreetMap pool, randomly cropped / rotated / mirrored) or a procedural
city, an English instruction, a random take-off point, no-fly zones and wind. Every miner answer is
flown in the CPU simulator and scored (planner.sim.score_components); scores feed the moving average
that becomes the weights. Journal: $PLANNER_STATUS_DIR (rounds, weights, snapshot) for the status API.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _dry_args() -> argparse.Namespace | None:
    if not any(a.startswith("--dry.miners") for a in sys.argv):
        return None
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry.miners", dest="miners", required=True)
    ap.add_argument("--dry.interval", dest="interval", type=float, default=120.0)
    ap.add_argument("--dry.timeout", dest="timeout", type=float, default=20.0)
    ap.add_argument("--dry.rounds", dest="rounds", type=int, default=None)
    ap.add_argument("--dry.procedural_share", dest="procedural_share", type=float, default=None)
    a, _ = ap.parse_known_args()
    return a


_dry = _dry_args()
if _dry is not None:
    from planner.dry import parse_miners, run_dry_validator

    run_dry_validator(parse_miners(_dry.miners), _dry.interval, _dry.timeout, os.environ.get("PLANNER_DISTRICTS_DIR"),
                      rounds=_dry.rounds, procedural_share=_dry.procedural_share)
    raise SystemExit(0)

import bittensor as bt  # noqa: E402

from planner.pool import load_pool  # noqa: E402
from template.base.validator import BaseValidatorNeuron  # noqa: E402
from template.validator import forward  # noqa: E402


class Validator(BaseValidatorNeuron):
    def __init__(self, config=None):
        super().__init__(config=config)
        bt.logging.info("load_state()")
        try:
            self.load_state()
        except FileNotFoundError:
            bt.logging.info("no saved state yet")
        self.pool = load_pool()
        self.pool_meta = {k: {"title": v.get("title"), "city": v.get("city"), "center": v.get("center"),
                              "half": v.get("half")} for k, v in self.pool.items()}
        self.rounds_total = 0
        bt.logging.info(f"district pool: {len(self.pool)} ({', '.join(sorted(self.pool))})")

    async def forward(self):
        return await forward(self)


if __name__ == "__main__":
    with Validator() as validator:
        while True:
            bt.logging.info(f"Validator running... {time.time()}")
            if validator.thread is not None and not validator.thread.is_alive():
                bt.logging.error("Validator run thread exited; terminating so the container restarts.")
                raise SystemExit(1)
            time.sleep(30)
