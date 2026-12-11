"""knx drone planner subnet: protocol drone-planner-v3 (pure Python core, no bittensor, no numpy).

  validator -> miner: an English instruction + the map of a real city district (building footprints,
                      heights, types; OpenStreetMap) or a procedural city, a take-off point, no-fly
                      zones and a wind (see planner.rounds.Round.public)
  miner -> validator: target id, goal type and waypoints [[x, y, z], ...] (metres, x east, y north)

The validator flies every answer in a CPU simulator (planner.sim) and scores it: distance to the
hidden goal, no-fly intrusions, collisions, path efficiency, flight time, clearance from buildings.

Map data (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright).
"""

PROTOCOL = "drone-planner-v3"
PROTOCOL_VERSION = 3
ATTRIBUTION = "© OpenStreetMap contributors (ODbL 1.0)"
