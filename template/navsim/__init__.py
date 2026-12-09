"""navsim — CPU drone navigation task, simulator and scorer for the drone subnet (netuid 4).

Protocol "drone-nav-v2" (carried inside the existing DroneNavSynapse fields, so v1 nodes still parse it):

  validator -> miner
    instruction             natural-language task ("Land on the roof of the tallest hospital ...")
    synthetic_context_json  {"navsim": {"version": 2, "scene": <Scene.to_dict()>, "start": [x, y, z]}}

  miner -> validator
    miner_response_json     {"navsim": {"waypoints": [[x, y, z], ...], "target_id": "B07",
                                        "goal": [x, y, z], "goal_type": "roof"}, ...}

The validator flies the returned waypoints in a point-mass multirotor simulation (acceleration
and speed limits, wind) against the procedurally generated city and scores the result: distance
to the hidden goal, collisions, path efficiency and flight time. Nothing here needs a GPU.
"""

PROTOCOL_VERSION = 2
