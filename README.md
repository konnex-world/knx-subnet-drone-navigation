# Konnex Drone Planner subnet (protocol `drone-planner-v3`)

A Bittensor-style subnet on the Konnex testnet. The validator gives every miner a drone mission in plain
English and the map of a real city district; the miner returns the target and a flight route; the
validator flies the route in a CPU simulator and scores it. No GPU, no paid APIs.

Site with live rounds: https://planner.testnet.konnex.world

## Round

validator -> miner (`template/protocol.py`, `PlannerSynapse`)

- `instruction` — e.g. `Hover 10 m above the tallest hotel north of the park. Stay out of the no-fly zones.`
- `scene_json` — the map: `area_half` (scene spans [-area_half, area_half] m in x east / y north),
  `landmarks`: `id`, `kind` (hotel, hospital, school, park, …, `building` when untyped), `color` (only when
  OpenStreetMap has `building:colour`), `height`, `obstacle`, `poly` (footprint), `anchor` (interior point),
  `edge` (cut by the map border: obstacle only, never the target)
- `start` — take-off point `[x, y, z]`
- `constraints_json` — `no_fly` zones (circles / polygons, forbidden at every altitude), `wind`
  (`vector_10m` m/s, the direction it blows to; stronger with height, log profile), `limits` of the drone

miner -> validator: `target_id`, `goal_type` (`roof` / `above` / `side` / `land`), `waypoints` `[[x, y, z], …]`
(≤ 300, flown in order from `start`), optional `confidence`, `model`, `miner_error`.

Goal geometry is public (`planner/tasks.py::goal_for`): roof → anchor at roof height + 0.5 m; above → anchor
at roof + N m; side → 6 m beyond the footprint edge in the named direction at the named altitude;
land → anchor of an open lot at 0.5 m.

## Score

The validator flies the waypoints (`planner/sim.py`): point-mass multirotor with a waypoint controller,
acceleration limits, airspeed cap 12 m/s (a headwind slows you down), gusts, buildings as solid prisms.

```
proximity = exp(-max(0, d - radius) / 10)        d: where the drone stopped vs the hidden goal
score     = proximity * (0.55 + 0.15 * efficiency + 0.20 * time + 0.10 * clearance)
            >= 0.6 if the goal is reached without no-fly intrusion
            x 0.1 for any no-fly intrusion, x 0.2 for a crash or leaving the map
efficiency = straight distance / flown distance
time       = validator reference flight time / your flight time (capped at 1)
clearance  = (smallest horizontal gap to buildings beside the path - 1 m) / 5 m, in [0, 1]
```

Scores feed a moving average; the validator sets weights from it every ~100 blocks.

## Anti-memorisation

- districts from OpenStreetMap (15 cities in the pool) plus procedural cities (20 % of rounds)
- every round: random crop window (half-size 165–200 m), random rotation (any angle) and mirror,
  shuffled landmark ids, random take-off point, 0–3 random no-fly zones across the direct line, random wind
- instructions: synonyms, relations (`north of`, `next to`), superlatives, colours, several templates,
  prefixes and constraint sentences; the district name is not sent
- the validator checks every round with its own reference planner, so every task is solvable

## Run a miner

```bash
git clone <this repo> && cd knx-subnet-drone-planner
pip install -r requirements.txt            # bittensor 9.7, torch (CPU), transformers
# base miner's sentence encoder (88 MB)
huggingface-cli download sentence-transformers/all-MiniLM-L6-v2 --local-dir models/all-MiniLM-L6-v2
btcli subnet register --netuid <NETUID> --subtensor.chain_endpoint <CHAIN> --wallet.name <w> --wallet.hotkey <h>
NAVSIM_ENCODER_DIR=models/all-MiniLM-L6-v2 python neurons/miner.py --netuid <NETUID> \
    --subtensor.chain_endpoint <CHAIN> --wallet.name <w> --wallet.hotkey <h> \
    --axon.port 8191 --axon.external_ip <your public ip> --axon.external_port 8191
```

The base miner (`planner/solver.py`) grounds the instruction with all-MiniLM-L6-v2 and plans with A*
around buildings and no-fly zones. To compete, replace `solve()`: better grounding of hard phrases,
routes that keep clear of buildings, lower altitudes in headwind, fewer detours.

Try it without a chain:

```bash
python neurons/miner.py --dry.http_port 8099 &
python neurons/validator.py --dry.miners mine=http://127.0.0.1:8099 --dry.interval 30 --dry.rounds 5
```

(`PLANNER_DISTRICTS_DIR` points the dry validator at a district pool; without one it uses procedural cities.)

## District pool (validators)

```bash
python tools/osm_fetch.py --all --cache-dir osm-cache          # one Overpass request per district, cached
python tools/build_pool.py --cache-dir osm-cache --out data/districts
```

## Subnet registration (operators)

`scripts/register_subnet.py` walks through funding, `register_network`, `start_call` (only if needed),
`burned_register` of both neurons, validator stake and `PLANNER_NETUID` in `.env`. Every step is a dry run
unless `--go` is given:

```bash
python scripts/register_subnet.py --step plan            # lock cost, expected netuid, balances
python scripts/register_subnet.py --step register-network --go
```

## Tests

```bash
python -m pytest -q tests/        # pure Python, no network, no torch
```

## Layout

- `planner/` — protocol core, no bittensor: `world.py` scenes, `osm.py` OpenStreetMap converter, `augment.py`
  per-round randomisation / no-fly zones / wind, `rounds.py` round builder and answer scoring, `sim.py`
  simulator and score, `astar.py` planner, `grounding.py` + `solver.py` base miner, `journal.py` status
  journal, `dry.py` chain-less HTTP mode, `wire.py` synapse fields
- `neurons/` — miner and validator; `template/` — bittensor subnet-template base classes
- `scripts/status_api.py` — public read-only JSON API for the site; `scripts/register_subnet.py` —
  step-by-step on-chain registration (dry by default); `web/site/` — the site
- `docker-compose.cpu.yml` — CPU stack (profiles `dry` and `live`)

## Data licence

Map data © OpenStreetMap contributors, available under the Open Database License 1.0
(https://www.openstreetmap.org/copyright). District files built by `tools/build_pool.py` and the scenes
sent to miners are derived databases under the ODbL; keep the attribution wherever they are shown.
Code: MIT (`LICENSE`).
