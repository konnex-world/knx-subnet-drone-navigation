# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# TODO(developer): Set your name
# Copyright © 2023 <your name>

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import json
import typing

import bittensor as bt

from template.openfly_policy_io import ACTION_LABELS_DRONE_NAV

# Action space aligned with the existing OpenFly dashboard flow.
ACTION_LABELS: dict[int, str] = dict(ACTION_LABELS_DRONE_NAV)
ALLOWED_ACTION_IDS: typing.Tuple[int, ...] = tuple(sorted(ACTION_LABELS.keys()))

DEFAULT_SYNTHETIC_INSTRUCTIONS: typing.Tuple[str, ...] = (
    "Proceed toward the most salient building ahead of the drone.",
    "Move forward and keep the rectangular gray building centered.",
    "Turn left and align with the nearest road corridor.",
    "Strafe right to avoid the obstacle and continue forward.",
    "Stop if the target landmark is reached or motion is unsafe.",
)


class DroneNavSynapse(bt.Synapse):
    """
    Subnet protocol for instruction mining and validator-side verification.

    Validator -> miner:
      - instruction: natural-language navigation instruction
      - task_id: deterministic per-round id
      - synthetic_context_json: optional context (pose/socket/meta)
      - frame_jpeg_b64: optional visual context

    Miner -> validator:
      - action_id: selected action id from ALLOWED_ACTION_IDS
      - confidence: model confidence [0..1], optional
      - miner_response_json: full structured response (competition/debug fields)
      - miner_error: non-empty when miner failed
    """

    version: str = "drone-nav-v1"
    instruction: str
    task_id: str
    synthetic_context_json: typing.Optional[str] = None
    frame_jpeg_b64: typing.Optional[str] = None

    action_id: typing.Optional[int] = None
    confidence: typing.Optional[float] = None
    miner_response_json: typing.Optional[str] = None
    miner_error: typing.Optional[str] = None

    def deserialize(self) -> typing.Dict[str, typing.Any]:
        raw = self.miner_response_json
        if not raw:
            return {
                "action_id": self.action_id,
                "confidence": self.confidence,
                "error": self.miner_error,
            }
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except (TypeError, ValueError):
            pass
        return {
            "action_id": self.action_id,
            "confidence": self.confidence,
            "error": self.miner_error,
            "raw": str(raw),
        }


class DroneMacroSynapse(bt.Synapse):
    """
    Organic user commands, protocol ``drone-nav-v1-macro`` (konnex/048). Separate synapse class, so miners that do not
    serve it simply answer 404 and do not take part; drone-nav-v2 rounds and weights are not affected.

    Validator -> miner (one request per macro move of a live command):
      - instruction: the operator's command (natural language)
      - task_id: command id (stable over the moves of one command)
      - step_index / max_steps: which macro move this is
      - frame_jpeg_b64: CURRENT forward camera frame of the drone (JPEG, ~768 px wide)
      - ref_frame_jpeg_b64: frame at the moment the command was given (optional, step_index > 0)
      - history_json: [{"summary", "motion_kind", "explain"}] moves already flown for this command
      - pose_json: {"x", "y", "z", "yaw"} metres / radians (z = altitude), optional
      - limits_json: per-move clamps and flight envelope (see template.organic.plan.default_limits)
      - mission_json / recent_frames_json: mission mode (konnex/051), see the fields below; absent for quick commands

    Miner -> validator:
      - plan_json: ONE macro move, schema in template.organic.plan (world_delta | discrete | exit | send_to_user;
        mission mode also orbit | look_at | photo | report)
      - confidence: 0..1
      - model: name of the policy that produced the plan (shown in the public feed)
      - miner_error: non-empty when the miner failed
    """

    version: str = "drone-nav-v1-macro"
    instruction: str = ""
    task_id: str = ""
    step_index: int = 0
    max_steps: int = 6
    frame_jpeg_b64: typing.Optional[str] = None
    ref_frame_jpeg_b64: typing.Optional[str] = None
    history_json: typing.Optional[str] = None
    pose_json: typing.Optional[str] = None
    limits_json: typing.Optional[str] = None
    # mission mode (konnex/051): {"mode","title","checklist":[{id,text,required,done}],"photos":[{n,caption,step}],
    # "start_pose","distance_from_start_m"}; and the last few frames (small JPEGs, oldest first) as a JSON list of base64
    mission_json: typing.Optional[str] = None
    recent_frames_json: typing.Optional[str] = None

    plan_json: typing.Optional[str] = None
    confidence: typing.Optional[float] = None
    model: typing.Optional[str] = None
    miner_error: typing.Optional[str] = None

    def deserialize(self) -> typing.Dict[str, typing.Any]:
        return {"plan_json": self.plan_json, "confidence": self.confidence, "model": self.model,
                "error": self.miner_error}
