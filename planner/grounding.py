"""Miner-side language grounding: instruction + scene -> target landmark, goal type and parameters.

A small sentence encoder (all-MiniLM-L6-v2, 22M params, CPU, 1 thread) maps phrases of the
instruction onto the scene vocabulary (building kinds, colours, superlatives, goal types), so
paraphrases such as "medical center" -> hospital or "multi-storey car park" -> parking garage are
resolved by similarity, not by a keyword table. Spatial structure (numbers, cardinal directions,
"next to") is parsed explicitly, then the scene is filtered geometrically.
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from typing import Any

from planner.world import BUILDING_KINDS, COLORS, OPEN_KINDS, Landmark, Scene, kind_matches, relation_holds

ENCODER_DIR = os.environ.get("NAVSIM_ENCODER_DIR", "/app/models/all-MiniLM-L6-v2")

# Glosses describe each class in plain words; they are what phrases are compared against.
KIND_GLOSS = {
    "office tower": "office tower, tall commercial high-rise skyscraper with offices",
    "apartment block": "apartment block, residential housing building with flats",
    "hospital": "hospital, medical facility treating patients",
    "school": "school building where children study",
    "warehouse": "warehouse, storage depot for goods",
    "hotel": "hotel where guests stay overnight",
    "shopping mall": "shopping mall, retail center with stores",
    "church": "church, chapel, place of worship",
    "police station": "police station, police headquarters",
    "fire station": "fire station, firehouse with fire engines",
    "library": "library with books",
    "parking garage": "parking garage, multi-level parking structure building",
    "park": "park, green public garden with trees",
    "parking lot": "parking lot, open ground-level parking area for cars",
    "plaza": "plaza, open town square",
    "soccer field": "soccer field, football pitch, sports ground",
}
# Kinds found only in real (OSM) districts; offered to the matcher only when the scene contains them,
# so procedural scenes are grounded exactly as before.
EXTRA_KIND_GLOSS = {
    "building": "a building",
    "high-rise": "high-rise, very tall building, tower",
    "office building": "office building, commercial office block",
    "house": "small house, family home",
    "university": "university or college campus building",
    "museum": "museum with exhibitions",
    "theatre": "theatre, theater, stage for plays and concerts",
    "train station": "train station, railway station",
    "town hall": "town hall, city hall",
    "government building": "government building, public administration office",
    "grandstand": "grandstand, stadium stand with spectator seating",
    "tower": "TV tower, television or telecommunication tower",
    "store": "store, shop, retail building",
    "place of worship": "place of worship, temple, mosque, synagogue",
    "sports field": "sports court, playing field, games court",
    "playground": "children's playground",
    "stadium grounds": "stadium grounds, the open pitch area inside a sports stadium",
}
# Generic classes ("building", "high-rise") must not win over a specific kind that is merely
# phrased with the word "building" ("school building", "high-rise office building").
GENERIC_PENALTY = {"building": 0.25, "high-rise": 0.1, "place of worship": 0.05}
COLOR_GLOSS = {c: c for c in COLORS}
SUP_GLOSS = {"tallest": "the tallest, highest one", "shortest": "the shortest, lowest one"}
GOAL_GLOSS = {
    "roof": "land on top of the building roof",
    "above": "hover in the air a number of meters above it",
    "side": "hover beside one wall facade of the building at some altitude",
    "land": "land on the ground in the middle of an open area",
}
DIR_WORDS = ("north", "south", "east", "west")
REL_RE = re.compile(
    r"\b(?:(?:to the )?(north|south|east|west) of|(next to|beside|right by|near|close to|adjacent to|by))\b", re.I)
SIDE_RE = re.compile(r"\b(north|south|east|west)(?:ern)?\s+(?:side|facade|façade|wall|face)\b", re.I)
NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m\b|meters?|metres?)", re.I)
# whole "by the west facade of" / "10 m high" phrases are removed before the relation split,
# so that "by" / "high" there are not read as a spatial relation / a building kind
SIDE_PHRASE_RE = re.compile(
    r"\b(?:(?:by|at|on|to|of|along|near)\s+)?(?:the\s+|its\s+)?(?:north|south|east|west)(?:ern)?\s+"
    r"(?:side|facade|façade|wall|face)(?:\s+of)?\b", re.I)
NUM_PHRASE_RE = re.compile(
    r"\b(?:from\s+|at\s+)?\d+(?:\.\d+)?\s*(?:m\b|meters?\b|metres?\b)"
    r"(?:\s+(?:high|up|above|altitude|in the air|over))?", re.I)
COLOR_MIN_SIM, COLOR_MIN_MARGIN = 0.55, 0.08


class Encoder:
    _inst: "Encoder | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(int(os.environ.get("NAVSIM_TORCH_THREADS", "1")))
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(ENCODER_DIR)
        self.model = AutoModel.from_pretrained(ENCODER_DIR).eval()
        self.cache: dict[str, Any] = {}

    @classmethod
    def get(cls) -> "Encoder":
        with cls._lock:
            if cls._inst is None:
                cls._inst = Encoder()
            return cls._inst

    def encode(self, texts: list[str]):
        torch = self.torch
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            with torch.inference_mode():
                b = self.tok(todo, padding=True, truncation=True, max_length=64, return_tensors="pt")
                out = self.model(**b).last_hidden_state
                mask = b["attention_mask"].unsqueeze(-1).float()
                emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
                emb = torch.nn.functional.normalize(emb, dim=-1)
            for t, e in zip(todo, emb):
                self.cache[t] = e
            if len(self.cache) > 20000:
                self.cache.clear()
        return torch.stack([self.cache[t] for t in texts])


@dataclass
class Grounding:
    target: Landmark
    goal_type: str
    params: dict[str, Any]
    confidence: float
    parse: dict[str, Any]


def _ngrams(words: list[str], nmax: int = 4) -> list[str]:
    out = []
    for n in range(1, nmax + 1):
        for i in range(0, len(words) - n + 1):
            out.append(" ".join(words[i:i + n]))
    return out


def _best(enc: Encoder, phrases: list[str], gloss: dict[str, str],
          penalty: dict[str, float] | None = None) -> tuple[str | None, float, str | None]:
    if not phrases:
        return None, 0.0, None
    keys = list(gloss)
    p = enc.encode(phrases)
    g = enc.encode([gloss[k] for k in keys])
    sim = p @ g.T  # [phrases, keys]
    val, idx = sim.max(dim=0)  # best phrase per key
    if penalty:
        val = val - enc.torch.tensor([penalty.get(k, 0.0) for k in keys], dtype=val.dtype)
    k = int(val.argmax())
    return keys[k], float(val[k]) + (penalty or {}).get(keys[k], 0.0), phrases[int(idx[k])]


def kind_gloss(scene: Scene) -> dict[str, str]:
    """Base vocabulary plus the real-district kinds this scene actually contains (and the derived
    "building" / "high-rise" classes whenever the scene has polygon footprints)."""
    present = {lm.kind for lm in scene.landmarks}
    if any(lm.poly for lm in scene.landmarks):
        present |= {"building"} | ({"high-rise"} if any(kind_matches(lm, "high-rise") for lm in scene.landmarks) else set())
    extra = {k: v for k, v in EXTRA_KIND_GLOSS.items() if k in present and k not in KIND_GLOSS}
    return {**KIND_GLOSS, **extra} if extra else KIND_GLOSS


STOP = {"drone", "the", "a", "an", "of", "to", "and", "its", "it", "on", "at", "in", "over", "from", "by", "up", "with"}


def _words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z\-']*", s.lower()) if w not in STOP]


def _color(enc: Encoder, words: list[str]) -> tuple[str | None, float, float, str | None]:
    """Best colour among unigrams/bigrams (hyphens read as spaces); needs a clear margin over the runner-up."""
    phrases = [w.replace("-", " ") for w in words if len(w) > 2]
    phrases += [f"{a} {b}".replace("-", " ") for a, b in zip(words, words[1:])]
    if not phrases:
        return None, 0.0, 0.0, None
    keys = list(COLOR_GLOSS)
    sim = enc.encode(phrases) @ enc.encode([COLOR_GLOSS[k] for k in keys]).T  # [phrases, colors]
    best_c, best_s, best_m, best_p = None, 0.0, 0.0, None
    for ph, row in zip(phrases, sim):
        v, ix = row.sort(descending=True)
        if float(v[0]) > best_s:
            best_c, best_s, best_m, best_p = keys[int(ix[0])], float(v[0]), float(v[0] - v[1]), ph
    return best_c, best_s, best_m, best_p


# Sentences about constraints ("Stay out of the no-fly zones.", "Mind the wind.") and leading labels
# ("Mission:") carry no target; protocol v3 validators may append / prepend them.
_CONSTRAINT_RE = re.compile(r"\b(no-fly|no fly|restricted|airspace|wind|zone|zones)\b", re.I)
_LABEL_RE = re.compile(r"^\s*[A-Za-z][A-Za-z ]{0,20}:\s+")


def task_sentence(instruction: str) -> str:
    """The part of the instruction that names the target (protocol v3 adds labels / constraint sentences)."""
    text = _LABEL_RE.sub("", instruction.strip())
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    keep = [p for p in parts if not _CONSTRAINT_RE.search(p)]
    return " ".join(keep or parts) or instruction


def ground(instruction: str, scene: Scene) -> Grounding:
    enc = Encoder.get()
    text = task_sentence(instruction)
    low = text.lower()
    nums = [float(x) for x in NUM_RE.findall(text)]
    side = SIDE_RE.search(text)

    # --- goal type: sentence-level similarity + structural cues
    gscores = (enc.encode([text]) @ enc.encode(list(GOAL_GLOSS.values())).T)[0]
    goal_scores = {k: float(v) for k, v in zip(GOAL_GLOSS, gscores)}
    if side:
        goal_scores["side"] += 0.3
    if nums and not side:
        goal_scores["above"] += 0.15
    if not side:
        goal_scores["side"] -= 0.3  # a side goal is undefined without a facade direction
    if not nums:
        goal_scores["above"] -= 0.3
        goal_scores["side"] -= 0.3

    # --- split target phrase / anchor phrase on the relation
    body = NUM_PHRASE_RE.sub(" ", SIDE_PHRASE_RE.sub(" ", low))
    rel = None
    m = REL_RE.search(body)
    target_part, anchor_part = body, ""
    if m:
        rel = (m.group(1) or "next to").lower()
        if rel in ("beside", "right by", "near", "close to", "adjacent to", "by"):
            rel = "next to"
        target_part, anchor_part = body[: m.start()], body[m.end():]
        anchor_part = re.split(r"\b(?:and|then|while)\b|[,.;]", anchor_part)[0]  # anchor ends with its clause
    target_part = re.split(r"\b(?:and|then|while)\b|[,;]", target_part)[0]  # the object of the first clause
    tw, aw = _words(target_part), _words(anchor_part)
    # attributes first; the words they used are then left out of the class (kind) phrase
    color, color_s, color_m, color_ph = _color(enc, tw)
    sup, sup_s, sup_ph = _best(enc, [w for w in tw if len(w) > 2], SUP_GLOSS)
    used = set()
    if color_ph and color_s >= COLOR_MIN_SIM and color_m >= COLOR_MIN_MARGIN:
        used |= set(color_ph.split())
    if sup_ph and sup_s >= 0.6:
        used.add(sup_ph)
    kw = [w for w in tw if w.replace("-", " ") not in used and w not in used] or tw
    kg = kind_gloss(scene)
    pen = GENERIC_PENALTY if kg is not KIND_GLOSS else None
    kind, kind_s, kind_ph = _best(enc, _ngrams(kw), kg, pen)
    anchor_kind, anchor_s = None, 0.0
    if rel and aw:
        anchor_kind, anchor_s, _ = _best(enc, _ngrams(aw), kg, pen)
    if color_s < COLOR_MIN_SIM or color_m < COLOR_MIN_MARGIN:
        color = None
    if sup_s < 0.6:
        sup = None

    cands = [lm for lm in scene.landmarks if kind_matches(lm, kind)]
    relaxed = []
    if color:
        c2 = [lm for lm in cands if lm.color == color]
        if c2:
            cands = c2
        else:
            relaxed.append("color")
    if rel and anchor_kind:
        anchors = [lm for lm in scene.landmarks if kind_matches(lm, anchor_kind)]
        c2 = [lm for lm in cands if any(relation_holds(lm, a, rel) for a in anchors if a.id != lm.id)]
        if c2:
            cands = c2
        else:
            relaxed.append("relation")
    if sup and cands:
        cands = [max(cands, key=lambda lm: lm.height) if sup == "tallest" else min(cands, key=lambda lm: lm.height)]
    if not cands:
        raise RuntimeError(f"no landmark of kind {kind!r} in scene")
    target = cands[0]

    if not target.obstacle:
        goal_scores["roof"] = goal_scores["side"] = -1.0
    else:
        goal_scores["land"] = -1.0
    goal_type = max(goal_scores, key=goal_scores.get)
    params: dict[str, Any] = {}
    if goal_type == "above":
        params["n"] = nums[0] if nums else 10.0
    if goal_type == "side":
        params["dir"] = (side.group(1).lower() if side else "south")
        params["a"] = nums[0] if nums else 10.0
    conf = max(0.05, min(0.99, kind_s * (1.0 / len(cands)) * (0.7 if relaxed else 1.0)))
    return Grounding(target=target, goal_type=goal_type, params=params, confidence=round(conf, 3), parse={
        "kind": kind, "kind_phrase": kind_ph, "kind_sim": round(kind_s, 3), "color": color,
        "color_sim": round(color_s, 3), "superlative": sup, "relation": rel, "anchor_kind": anchor_kind,
        "anchor_sim": round(anchor_s, 3), "goal_scores": {k: round(v, 3) for k, v in goal_scores.items()},
        "relaxed": relaxed, "candidates": len(cands),
    })


def is_open(kind: str) -> bool:
    from planner.world import EXTRA_OPEN_KINDS

    return kind in OPEN_KINDS or kind in EXTRA_OPEN_KINDS or (kind not in BUILDING_KINDS and kind not in EXTRA_KIND_GLOSS)
