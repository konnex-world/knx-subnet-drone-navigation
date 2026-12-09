"""Validator-side task generation: pick a target, describe it in natural language, compute the hidden goal."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from template.navsim.world import DIRECTIONS, Landmark, Scene, generate_scene, relation_holds

KIND_SYNONYMS: dict[str, tuple[str, ...]] = {
    "office tower": ("office tower", "skyscraper", "high-rise office building", "business tower"),
    "apartment block": ("apartment block", "residential building", "block of flats", "apartment building"),
    "hospital": ("hospital", "medical center", "clinic building"),
    "school": ("school", "school building", "schoolhouse"),
    "warehouse": ("warehouse", "storage depot", "distribution warehouse"),
    "hotel": ("hotel", "hotel building"),
    "shopping mall": ("shopping mall", "shopping center", "mall"),
    "church": ("church", "chapel"),
    "police station": ("police station", "police headquarters", "police precinct"),
    "fire station": ("fire station", "firehouse", "fire department building"),
    "library": ("library", "public library"),
    "parking garage": ("parking garage", "multi-storey car park", "parking structure"),
    "park": ("park", "public park", "green park"),
    "parking lot": ("parking lot", "open-air car park", "surface parking area"),
    "plaza": ("plaza", "town square", "public square"),
    "soccer field": ("soccer field", "football pitch", "sports field"),
}
COLOR_SYNONYMS: dict[str, tuple[str, ...]] = {
    "red": ("red", "bright red", "brick-red"),
    "blue": ("blue", "navy blue"),
    "white": ("white", "white-painted"),
    "gray": ("gray", "grey", "concrete-gray"),
    "green": ("green", "green-painted"),
    "yellow": ("yellow", "mustard-yellow"),
    "black": ("black", "jet-black"),
    "brown": ("brown", "tan-brown"),
}
SUPERLATIVES = {"tallest": ("tallest", "highest"), "shortest": ("lowest", "shortest")}
RELATIONS = {
    "next to": ("next to", "beside", "right by", "near"),
    "north": ("north of", "to the north of"),
    "south": ("south of", "to the south of"),
    "east": ("east of", "to the east of"),
    "west": ("west of", "to the west of"),
}
GOAL_RADIUS = {"roof": 3.0, "above": 3.0, "side": 4.0, "land": 5.0}

TEMPLATES = {
    "roof": (
        "Land on the roof of the {d}.",
        "Touch down on top of the {d}.",
        "Fly over to the {d} and land on its rooftop.",
        "Take the drone to the {d} and set it down on the roof.",
    ),
    "above": (
        "Hover {n} meters above the {d}.",
        "Climb to {n} m over the {d} and hold position.",
        "Position the drone {n} metres directly above the {d}.",
        "Go to the {d} and keep station {n} meters over it.",
    ),
    "side": (
        "Fly to the {dir} side of the {d} and hold at {a} meters altitude.",
        "Hover {a} m high by the {dir} facade of the {d}.",
        "Inspect the {dir} wall of the {d} from {a} meters up.",
        "Move to the {dir} face of the {d} and hover at a height of {a} m.",
    ),
    "land": (
        "Land in the middle of the {d}.",
        "Set down at the center of the {d}.",
        "Fly to the {d} and land in its centre.",
    ),
}


@dataclass
class Task:
    scene: Scene
    target_id: str
    goal_type: str
    params: dict[str, Any]
    instruction: str
    goal: tuple[float, float, float]
    radius: float

    def public_context(self) -> dict[str, Any]:
        """What the miner gets (no target / goal)."""
        return {"navsim": {"version": 2, "scene": self.scene.to_dict(), "start": list(self.scene.start)}}

    def truth(self) -> dict[str, Any]:
        return {"target_id": self.target_id, "goal_type": self.goal_type, "params": self.params,
                "goal": [round(v, 2) for v in self.goal], "radius": self.radius}


def goal_for(target: Landmark, goal_type: str, params: dict[str, Any]) -> tuple[float, float, float]:
    """Goal geometry is part of the public protocol (miners may use it)."""
    if goal_type == "roof":
        return (target.cx, target.cy, target.height + 0.5)
    if goal_type == "above":
        return (target.cx, target.cy, target.height + float(params["n"]))
    if goal_type == "side":
        ux, uy = DIRECTIONS[params["dir"]]
        off = (target.sx / 2 if ux else target.sy / 2) + 6.0
        return (target.cx + ux * off, target.cy + uy * off, float(params["a"]))
    if goal_type == "land":
        return (target.cx, target.cy, 0.5)
    raise ValueError(goal_type)


def matches(scene: Scene, desc: dict[str, Any]) -> list[Landmark]:
    """Landmarks satisfying a structured description (kind, color, superlative, relation+anchor)."""
    cands = [lm for lm in scene.landmarks if lm.kind == desc["kind"]]
    if desc.get("color"):
        cands = [lm for lm in cands if lm.color == desc["color"]]
    if desc.get("rel"):
        anchors = [lm for lm in scene.landmarks if lm.kind == desc["anchor_kind"]]
        cands = [lm for lm in cands if any(relation_holds(lm, a, desc["rel"]) for a in anchors if a.id != lm.id)]
    if desc.get("sup") and cands:
        key = (lambda lm: lm.height)
        best = max(cands, key=key) if desc["sup"] == "tallest" else min(cands, key=key)
        cands = [best]
    return cands


def _unique_descriptions(scene: Scene, target: Landmark) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    kind_counts: dict[str, int] = {}
    for lm in scene.landmarks:
        kind_counts[lm.kind] = kind_counts.get(lm.kind, 0) + 1
    unique_anchor_kinds = [k for k, c in kind_counts.items() if c == 1 and k != target.kind]
    base = {"kind": target.kind}
    variants: list[dict[str, Any]] = [base]
    if target.color:
        variants.append({**base, "color": target.color})
    if target.obstacle:
        for sup in SUPERLATIVES:
            variants.append({**base, "sup": sup})
            if target.color:
                variants.append({**base, "color": target.color, "sup": sup})
    for ak in unique_anchor_kinds:
        for rel in RELATIONS:
            variants.append({**base, "rel": rel, "anchor_kind": ak})
            if target.color:
                variants.append({**base, "color": target.color, "rel": rel, "anchor_kind": ak})
    for v in variants:
        m = matches(scene, v)
        if len(m) == 1 and m[0].id == target.id:
            out.append(v)
    return out


def render_description(desc: dict[str, Any], rng: random.Random) -> str:
    parts = []
    if desc.get("sup"):
        parts.append(rng.choice(SUPERLATIVES[desc["sup"]]))
    if desc.get("color"):
        parts.append(rng.choice(COLOR_SYNONYMS[desc["color"]]))
    parts.append(rng.choice(KIND_SYNONYMS[desc["kind"]]))
    s = " ".join(parts)
    if desc.get("rel"):
        s += f" {rng.choice(RELATIONS[desc['rel']])} the {rng.choice(KIND_SYNONYMS[desc['anchor_kind']])}"
    return s


def make_task(seed: int) -> Task:
    rng = random.Random(seed * 7919 + 17)
    for attempt in range(50):
        scene = generate_scene(seed + attempt * 100003)
        targets = list(scene.landmarks)
        rng.shuffle(targets)
        for target in targets:
            descs = _unique_descriptions(scene, target)
            if not descs:
                continue
            # prefer descriptions that need more than the bare kind (harder grounding)
            rich = [d for d in descs if len(d) > 1]
            desc = rng.choice(rich if rich and rng.random() < 0.8 else descs)
            if target.obstacle:
                goal_type = rng.choice(["roof", "above", "side"])
            else:
                goal_type = rng.choice(["land", "above"])
            params: dict[str, Any] = {}
            if goal_type == "above":
                params["n"] = rng.choice([5, 8, 10, 15])
            if goal_type == "side":
                params["dir"] = rng.choice(list(DIRECTIONS))
                params["a"] = rng.choice([5, 8, 10, 12])
            d = render_description(desc, rng)
            tmpl = rng.choice(TEMPLATES[goal_type])
            text = tmpl.format(d=d, n=params.get("n"), a=params.get("a"), dir=params.get("dir"))
            return Task(scene=scene, target_id=target.id, goal_type=goal_type, params={**params, "desc": desc},
                        instruction=text, goal=goal_for(target, goal_type, params), radius=GOAL_RADIUS[goal_type])
    raise RuntimeError("could not generate a task")
