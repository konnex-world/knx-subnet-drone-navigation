"""Validator-side task generation: pick a target, describe it in natural language, compute the hidden goal."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from template.navsim.world import DIRECTIONS, Landmark, Scene, generate_scene, kind_matches, relation_holds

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
    # real (OSM) districts only
    "building": ("building",),
    "high-rise": ("high-rise", "high-rise building", "tall tower"),
    "office building": ("office building", "office block", "commercial office building"),
    "house": ("house", "small house", "residential house"),
    "university": ("university building", "college building", "campus building"),
    "museum": ("museum", "museum building"),
    "theatre": ("theatre", "theater", "playhouse"),
    "train station": ("train station", "railway station", "station building"),
    "town hall": ("town hall", "city hall"),
    "government building": ("government building", "public administration building"),
    "grandstand": ("grandstand", "stadium stand", "spectator stand"),
    "tower": ("TV tower", "television tower", "telecommunication tower"),
    "store": ("store", "shop", "retail building"),
    "place of worship": ("place of worship", "temple"),
    "sports field": ("sports court", "playing field", "games court"),
    "playground": ("playground", "children's playground"),
    "stadium grounds": ("stadium grounds", "stadium pitch area", "arena grounds"),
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


SIDE_OFFSET = 6.0


def goal_for(target: Landmark, goal_type: str, params: dict[str, Any]) -> tuple[float, float, float]:
    """Goal geometry is part of the public protocol (miners may use it). Polygon landmarks use their
    interior anchor point; a side goal sits SIDE_OFFSET m beyond the footprint's far edge, measured
    from the anchor along the requested direction (for boxes this is exactly the old formula)."""
    if goal_type == "roof":
        return (target.ax, target.ay, target.height + 0.5)
    if goal_type == "above":
        return (target.ax, target.ay, target.height + float(params["n"]))
    if goal_type == "side":
        ux, uy = DIRECTIONS[params["dir"]]
        off = target.extent(ux, uy) + SIDE_OFFSET
        return (target.ax + ux * off, target.ay + uy * off, float(params["a"]))
    if goal_type == "land":
        return (target.ax, target.ay, 0.5)
    raise ValueError(goal_type)


def _rel(scene: Scene, target: Landmark, anchor: Landmark, rel: str) -> bool:
    cache = scene.cache.setdefault("rel", {})
    key = (target.id, anchor.id, rel)
    if key not in cache:
        cache[key] = relation_holds(target, anchor, rel)
    return cache[key]


def matches(scene: Scene, desc: dict[str, Any]) -> list[Landmark]:
    """Landmarks satisfying a structured description (kind, color, superlative, relation+anchor)."""
    cands = [lm for lm in scene.landmarks if kind_matches(lm, desc["kind"])]
    if desc.get("color"):
        cands = [lm for lm in cands if lm.color == desc["color"]]
    if desc.get("rel"):
        anchors = [lm for lm in scene.landmarks if kind_matches(lm, desc["anchor_kind"])]
        cands = [lm for lm in cands if any(_rel(scene, lm, a, desc["rel"]) for a in anchors if a.id != lm.id)]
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


# ------------------------------------------------------------------ real (OSM) districts
GENERIC_KINDS = ("building", "high-rise")
GOAL_CLEARANCE = 4.5  # side / landing goals keep this much horizontal distance from any footprint


def _goal_is_clear(scene: Scene, target: Landmark, goal_type: str, goal: tuple[float, float, float]) -> bool:
    """Reject goals that no drone could physically reach in a dense real district: a facade point that
    lands inside the neighbouring building, a 'land' point next to a kiosk inside the park, a goal
    above the simulator ceiling."""
    gx, gy, gz = goal
    lim = scene.area_half - 5.0
    if abs(gx) > lim or abs(gy) > lim:
        return False
    for lm in scene.buildings:
        if goal_type in ("roof", "above") and lm.id == target.id:
            continue
        if lm.height <= 0.3:
            continue
        d = lm.dist_xy(gx, gy)
        if goal_type in ("roof", "above"):
            # something else overhanging the roof goal (another part/building taller than the goal)
            if d <= 0.0 and lm.height >= gz - 0.5:
                return False
        elif d < GOAL_CLEARANCE:
            return False
    return True


def _kind_counts(scene: Scene) -> dict[str, int]:
    out: dict[str, int] = {}
    for lm in scene.landmarks:
        out[lm.kind] = out.get(lm.kind, 0) + 1
    return out


def _scene_descriptions(scene: Scene, target: Landmark) -> list[dict[str, Any]]:
    """Unique descriptions for a real district. Besides the tagged kind, a building may be described by
    the derived classes "building" / "high-rise" (always true from geometry). Colour is used only when
    OSM gave one (building:colour); untagged attributes are never invented."""
    anchor_kinds = [k for k in _kind_counts(scene) if k != target.kind
                    and sum(1 for lm in scene.landmarks if kind_matches(lm, k)) == 1]
    out = [d for d in _unique_descriptions(scene, target)
           if not d.get("rel") or d["anchor_kind"] in anchor_kinds]
    if target.obstacle:
        gens = ["building"] + (["high-rise"] if target.height >= 60.0 else [])
        for g in gens:
            variants: list[dict[str, Any]] = []
            for sup in SUPERLATIVES:
                for ak in anchor_kinds:
                    for rel in RELATIONS:
                        variants.append({"kind": g, "sup": sup, "rel": rel, "anchor_kind": ak})
            for ak in anchor_kinds:
                for rel in RELATIONS:
                    variants.append({"kind": g, "rel": rel, "anchor_kind": ak})
            if target.color:
                variants += [{"kind": g, "color": target.color, "rel": r, "anchor_kind": ak}
                             for ak in anchor_kinds for r in RELATIONS]
            for v in variants:
                m = matches(scene, v)
                if len(m) == 1 and m[0].id == target.id:
                    out.append(v)
    return out


def make_task_in_scene(scene: Scene, seed: int, prefer_typed: float = 0.85) -> Task:
    """A task in a fixed (e.g. OSM) scene. Targets with a tagged type are preferred; goals that are not
    physically clear are skipped. Deterministic for a given (scene, seed)."""
    rng = random.Random(seed * 7919 + 23)
    targets = list(scene.landmarks)
    rng.shuffle(targets)
    typed = [t for t in targets if t.kind not in GENERIC_KINDS]
    generic = [t for t in targets if t.kind in GENERIC_KINDS]
    order = typed + generic if rng.random() < prefer_typed else generic + typed
    for target in order:
        descs = _scene_descriptions(scene, target)
        if not descs:
            continue
        rng.shuffle(descs)
        goal_types = ["roof", "above", "side"] if target.obstacle else ["land", "above"]
        rng.shuffle(goal_types)
        for goal_type in goal_types:
            params: dict[str, Any] = {}
            if goal_type == "above":
                params["n"] = rng.choice([5, 8, 10, 15])
            if goal_type == "side":
                params["dir"] = rng.choice(list(DIRECTIONS))
                params["a"] = rng.choice([5, 8, 10, 12])
            goal = goal_for(target, goal_type, params)
            if not _goal_is_clear(scene, target, goal_type, goal):
                continue
            # prefer naming the target by its own tagged type; generic "building" phrasing otherwise
            own = [d for d in descs if d["kind"] == target.kind]
            pool = own if own and rng.random() < 0.7 else descs
            rich_pool = [d for d in pool if len(d) > 1]
            desc = (rich_pool if rich_pool and rng.random() < 0.8 else pool)[0]
            d = render_description(desc, rng)
            tmpl = rng.choice(TEMPLATES[goal_type])
            text = tmpl.format(d=d, n=params.get("n"), a=params.get("a"), dir=params.get("dir"))
            return Task(scene=scene, target_id=target.id, goal_type=goal_type, params={**params, "desc": desc},
                        instruction=text, goal=goal, radius=GOAL_RADIUS[goal_type])
    raise RuntimeError("could not generate a task in this scene")
