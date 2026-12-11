"""PlannerSynapse — protocol drone-planner-v3.

validator -> miner
  protocol          "drone-planner-v3"
  task_id           round id
  instruction       English task, e.g. "Hover 10 m above the tallest hotel north of the park. Stay out of the no-fly zones."
  scene_json        JSON: {"area_half", "start", "landmarks": [{"id", "kind", "color", "cx", "cy", "sx", "sy", "height",
                    "obstacle", "poly"?, "anchor"?, "edge"?}, ...], "source", "attribution"}; metres, x east, y north
  start             [x, y, z] take-off point
  constraints_json  JSON: {"no_fly": [{"id", "shape": "circle", "center", "radius"} | {"id", "shape": "polygon", "poly"}],
                    "wind": {"vector_10m": [wx, wy], "profile": "log", "z0_m", "max_factor", "gust_sigma"},
                    "limits": {"airspeed_mps", "climb_mps", "descent_mps", "max_time_s", "max_waypoints", ...}}

miner -> validator
  target_id         id of the landmark the instruction refers to
  goal_type         roof | above | side | land
  waypoints         [[x, y, z], ...] flown in order from `start`; the last one is where the drone stops
  confidence, model, miner_error   optional

See planner/__init__.py and README.md for the scoring.
"""

import typing

import bittensor as bt


class PlannerSynapse(bt.Synapse):
    protocol: str = "drone-planner-v3"
    task_id: str = ""
    instruction: str = ""
    scene_json: str = ""
    start: typing.List[float] = []
    constraints_json: str = ""

    target_id: typing.Optional[str] = None
    goal_type: typing.Optional[str] = None
    waypoints: typing.Optional[typing.List[typing.List[float]]] = None
    confidence: typing.Optional[float] = None
    model: typing.Optional[str] = None
    miner_error: typing.Optional[str] = None

    def deserialize(self) -> typing.Dict[str, typing.Any]:
        return {"target_id": self.target_id, "goal_type": self.goal_type, "waypoints": self.waypoints,
                "confidence": self.confidence, "model": self.model, "miner_error": self.miner_error}
