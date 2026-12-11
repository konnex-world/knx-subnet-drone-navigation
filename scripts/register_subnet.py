#!/usr/bin/env python3
"""Register the drone planner subnet and its two neurons on the Konnex testnet, step by step.

Read-only unless ``--go`` is given. Every step is separate, so the owner can approve them one at a time.

  plan              (default) lock cost, expected netuid, balances, what is registered already
  fund              transfer tKNX from a funding wallet to the planner owner / miner / validator coldkeys
  register-network  register_network from the planner-owner coldkey (pays the lock, ~1000 tKNX)
  start-call        start_call on the new netuid, only if SubtokenEnabled is false
  register-neurons  burned_register of the planner-miner and planner-validator hotkeys
  stake             add_stake from the planner-validator coldkey to its hotkey (validator permit)
  env               write PLANNER_NETUID=<n> into ./.env for docker compose

Run inside the runtime image from the deployment folder, e.g. on konnex-app:

  cd /home/ubuntu/knx-west/drone-planner
  docker run --rm --cpus 0.5 -m 768m -v "$PWD":/app -w /app \
      -v /home/ubuntu/knx-west/drone-navigation/xsubnet-template/wallets:/src-wallets:ro \
      --entrypoint python3 xsubnet-drone-miner:local scripts/register_subnet.py --step plan

Wallets (unencrypted keyfiles, mnemonics are NOT read by this script):
  owner      ./wallets-owner/planner-owner   (coldkey pays the lock, hotkey becomes the subnet owner hotkey)
  miner      ./wallets/planner-miner
  validator  ./wallets/planner-validator
  funding    --fund-path /src-wallets --fund-name validator   (only for --step fund)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import bittensor as bt
from bittensor.utils.balance import Balance

ENDPOINT = "ws://2.31.21.153:9945"


def wallet(path: str, name: str, hotkey: str = "default") -> "bt.Wallet":
    return bt.wallet(name=name, hotkey=hotkey, path=path)


def tao(x: Balance | None) -> str:
    return "?" if x is None else f"{float(x.tao):,.4f} tKNX"


def owned_netuids(st, cold_ss58: str) -> list[int]:
    out = []
    for n in range(st.get_total_subnets() or 0):
        try:
            owner = st.substrate.query("SubtensorModule", "SubnetOwner", [n])
            owner = getattr(owner, "value", owner)
        except Exception:
            continue
        if owner == cold_ss58:
            out.append(n)
    return out


def subnet_flag(st, item: str, netuid: int):
    v = st.substrate.query("SubtensorModule", item, [netuid])
    return getattr(v, "value", v)


def resolve_netuid(st, args, owner) -> int:
    if args.netuid is not None:
        return args.netuid
    mine = owned_netuids(st, owner.coldkeypub.ss58_address)
    if not mine:
        sys.exit("no subnet owned by planner-owner yet: run --step register-network first or pass --netuid")
    return mine[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default="plan",
                    choices=["plan", "fund", "register-network", "start-call", "register-neurons", "stake", "env"])
    ap.add_argument("--go", action="store_true", help="really send the extrinsic(s); without it nothing is sent")
    ap.add_argument("--endpoint", default=ENDPOINT)
    ap.add_argument("--netuid", type=int, default=None, help="default: the last subnet owned by planner-owner")
    ap.add_argument("--owner-path", default="./wallets-owner")
    ap.add_argument("--wallets-path", default="./wallets")
    ap.add_argument("--fund-path", default="/src-wallets")
    ap.add_argument("--fund-name", default="validator")
    ap.add_argument("--fund-owner", type=float, default=1100.0, help="tKNX to the owner coldkey (lock + fees)")
    ap.add_argument("--fund-miner", type=float, default=5.0)
    ap.add_argument("--fund-validator", type=float, default=1005.0)
    ap.add_argument("--stake", type=float, default=1000.0, help="tKNX staked to the validator hotkey")
    args = ap.parse_args()

    st = bt.subtensor(network=args.endpoint)
    owner = wallet(args.owner_path, "planner-owner")
    miner = wallet(args.wallets_path, "planner-miner")
    val = wallet(args.wallets_path, "planner-validator")
    roles = [("owner", owner), ("miner", miner), ("validator", val)]

    if args.step == "plan":
        total = st.get_total_subnets()
        print(f"endpoint {args.endpoint}  block {st.get_current_block()}")
        print(f"lock cost now: {tao(st.get_subnet_burn_cost())}; TotalNetworks={total} -> a new subnet gets netuid {total}"
              " (unless a dissolved netuid is reused)")
        for role, w in roles:
            cold, hot = w.coldkeypub.ss58_address, w.hotkey.ss58_address
            print(f"{role:9s} cold {cold} {tao(st.get_balance(cold))}  hot {hot}")
        mine = owned_netuids(st, owner.coldkeypub.ss58_address)
        print("subnets owned by planner-owner:", mine or "none")
        for n in mine:
            print(f"  netuid {n}: SubtokenEnabled={subnet_flag(st, 'SubtokenEnabled', n)}"
                  f" burn={tao(st.recycle(n))}"
                  f" miner_registered={st.is_hotkey_registered(miner.hotkey.ss58_address, n)}"
                  f" validator_registered={st.is_hotkey_registered(val.hotkey.ss58_address, n)}")
        return

    def send(desc: str, fn):
        print(("SEND " if args.go else "DRY  ") + desc)
        if not args.go:
            return None
        res = fn()
        print("  ->", res)
        return res

    if args.step == "fund":
        src = wallet(args.fund_path, args.fund_name)
        print(f"funding coldkey {src.coldkeypub.ss58_address} {tao(st.get_balance(src.coldkeypub.ss58_address))}")
        for (role, w), amount in zip(roles, (args.fund_owner, args.fund_miner, args.fund_validator)):
            if amount <= 0:
                continue
            dest = w.coldkeypub.ss58_address
            send(f"transfer {amount} tKNX -> {role} cold {dest}",
                 lambda d=dest, a=amount: st.transfer(wallet=src, dest=d, amount=Balance.from_tao(a),
                                                      wait_for_inclusion=True, wait_for_finalization=False))
        return

    if args.step == "register-network":
        before = owned_netuids(st, owner.coldkeypub.ss58_address)
        print(f"lock {tao(st.get_subnet_burn_cost())}; owner balance {tao(st.get_balance(owner.coldkeypub.ss58_address))};"
              f" owner hotkey {owner.hotkey.ss58_address}; already owned: {before or 'none'}")
        if send("register_network (owner coldkey pays the lock)",
                lambda: st.register_subnet(wallet=owner, wait_for_inclusion=True, wait_for_finalization=False)):
            after = owned_netuids(st, owner.coldkeypub.ss58_address)
            new = sorted(set(after) - set(before))
            print("new netuid:", new or after)
        return

    netuid = resolve_netuid(st, args, owner)
    print(f"netuid {netuid}")

    if args.step == "start-call":
        enabled = subnet_flag(st, "SubtokenEnabled", netuid)
        print(f"SubtokenEnabled={enabled}")
        if enabled:
            print("nothing to do")
            return
        send(f"start_call({netuid}) from the owner coldkey",
             lambda: st.start_call(wallet=owner, netuid=netuid, wait_for_inclusion=True, wait_for_finalization=False))
        return

    if args.step == "register-neurons":
        print(f"burn {tao(st.recycle(netuid))}")
        for role, w in roles[1:]:
            hot = w.hotkey.ss58_address
            if st.is_hotkey_registered(hot, netuid):
                print(f"{role} hotkey {hot} already registered")
                continue
            for attempt in range(1, 31):  # TargetRegistrationsPerInterval = 1: the 2nd may wait for the next interval
                ok = send(f"burned_register {role} hotkey {hot} (attempt {attempt})",
                          lambda w=w: st.burned_register(wallet=w, netuid=netuid,
                                                         wait_for_inclusion=True, wait_for_finalization=False))
                if not args.go or ok or st.is_hotkey_registered(hot, netuid):
                    break
                time.sleep(60)
        return

    if args.step == "stake":
        hot = val.hotkey.ss58_address
        if not st.is_hotkey_registered(hot, netuid):
            sys.exit("validator hotkey is not registered on this netuid yet")
        send(f"add_stake {args.stake} tKNX planner-validator cold -> hot {hot} on netuid {netuid}",
             lambda: st.add_stake(wallet=val, hotkey_ss58=hot, netuid=netuid, amount=Balance.from_tao(args.stake),
                                  wait_for_inclusion=True, wait_for_finalization=False))
        return

    if args.step == "env":
        p = Path(".env")
        lines = [ln for ln in (p.read_text().splitlines() if p.exists() else []) if not ln.startswith("PLANNER_NETUID=")]
        lines.append(f"PLANNER_NETUID={netuid}")
        if send(f"write PLANNER_NETUID={netuid} to {p.resolve()}", lambda: True):
            p.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
