"""Procedural city scenes: buildings (box obstacles) and open lots (parks, parking lots...)."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

AREA_HALF = 120.0  # scene spans [-120, 120] m in x (east) and y (north)
LOT = 40.0  # lot pitch; streets run between lots
GRID = 6  # 6 x 6 lots

BUILDING_KINDS: dict[str, tuple[float, float]] = {
    # kind: (min height, max height) in metres
    "office tower": (45.0, 90.0),
    "apartment block": (18.0, 40.0),
    "hospital": (15.0, 35.0),
    "school": (8.0, 16.0),
    "warehouse": (8.0, 14.0),
    "hotel": (25.0, 60.0),
    "shopping mall": (10.0, 20.0),
    "church": (15.0, 30.0),
    "police station": (8.0, 16.0),
    "fire station": (8.0, 14.0),
    "library": (8.0, 18.0),
    "parking garage": (10.0, 20.0),
}
OPEN_KINDS = ("park", "parking lot", "plaza", "soccer field")
COLORS = ("red", "blue", "white", "gray", "green", "yellow", "black", "brown")


@dataclass
class Landmark:
    id: str
    kind: str
    color: str | None
    cx: float
    cy: float
    sx: float  # full size along x
    sy: float  # full size along y
    height: float  # 0 for open lots
    obstacle: bool

    def box(self) -> tuple[float, float, float, float, float]:
        return (self.cx - self.sx / 2, self.cx + self.sx / 2, self.cy - self.sy / 2, self.cy + self.sy / 2, self.height)

    def contains_xy(self, x: float, y: float, margin: float = 0.0) -> bool:
        return abs(x - self.cx) <= self.sx / 2 + margin and abs(y - self.cy) <= self.sy / 2 + margin


@dataclass
class Scene:
    seed: int
    landmarks: list[Landmark] = field(default_factory=list)
    start: tuple[float, float, float] = (0.0, 0.0, 1.0)

    @property
    def buildings(self) -> list[Landmark]:
        return [lm for lm in self.landmarks if lm.obstacle]

    def by_id(self, lid: str) -> Landmark | None:
        for lm in self.landmarks:
            if lm.id == lid:
                return lm
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "area_half": AREA_HALF,
            "start": [round(v, 2) for v in self.start],
            "landmarks": [
                {**asdict(lm), "cx": round(lm.cx, 2), "cy": round(lm.cy, 2), "sx": round(lm.sx, 2),
                 "sy": round(lm.sy, 2), "height": round(lm.height, 2)}
                for lm in self.landmarks
            ],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Scene":
        lms = [
            Landmark(
                id=str(x["id"]), kind=str(x["kind"]), color=x.get("color"), cx=float(x["cx"]), cy=float(x["cy"]),
                sx=float(x["sx"]), sy=float(x["sy"]), height=float(x["height"]), obstacle=bool(x["obstacle"]),
            )
            for x in d.get("landmarks", [])
        ]
        st = d.get("start") or [0.0, 0.0, 1.0]
        return Scene(seed=int(d.get("seed", 0)), landmarks=lms, start=(float(st[0]), float(st[1]), float(st[2])))


def generate_scene(seed: int) -> Scene:
    rng = random.Random(seed)
    landmarks: list[Landmark] = []
    lot_centers = [(-AREA_HALF + LOT / 2 + i * LOT, -AREA_HALF + LOT / 2 + j * LOT) for i in range(GRID) for j in range(GRID)]
    rng.shuffle(lot_centers)
    n_open = rng.randint(4, 6)
    bi = oi = 0
    # guarantee repeated kinds/colours so that a bare keyword is rarely enough to identify a target
    kinds = list(BUILDING_KINDS)
    for idx, (lx, ly) in enumerate(lot_centers):
        if idx < n_open:
            kind = OPEN_KINDS[idx % len(OPEN_KINDS)] if idx < len(OPEN_KINDS) else rng.choice(OPEN_KINDS)
            oi += 1
            landmarks.append(Landmark(id=f"L{oi:02d}", kind=kind, color=None, cx=lx, cy=ly,
                                      sx=rng.uniform(24, 30), sy=rng.uniform(24, 30), height=0.0, obstacle=False))
            continue
        kind = rng.choice(kinds) if rng.random() < 0.55 else rng.choice(kinds[:6])
        hmin, hmax = BUILDING_KINDS[kind]
        sx, sy = rng.uniform(12, 24), rng.uniform(12, 24)
        cx = lx + rng.uniform(-(LOT / 2 - 6 - sx / 2), LOT / 2 - 6 - sx / 2)
        cy = ly + rng.uniform(-(LOT / 2 - 6 - sy / 2), LOT / 2 - 6 - sy / 2)
        bi += 1
        landmarks.append(Landmark(id=f"B{bi:02d}", kind=kind, color=rng.choice(COLORS), cx=cx, cy=cy, sx=sx, sy=sy,
                                  height=round(rng.uniform(hmin, hmax), 1), obstacle=True))
    # start on a street intersection near a corner, 1 m above ground
    sx_ = rng.choice([-1, 1]) * (AREA_HALF - LOT)
    sy_ = rng.choice([-1, 1]) * (AREA_HALF - LOT)
    return Scene(seed=seed, landmarks=landmarks, start=(sx_, sy_, 1.0))


# ------------------------------------------------------------------ spatial relations
DIRECTIONS = {"north": (0.0, 1.0), "south": (0.0, -1.0), "east": (1.0, 0.0), "west": (-1.0, 0.0)}


def relation_holds(target: Landmark, anchor: Landmark, rel: str) -> bool:
    dx, dy = target.cx - anchor.cx, target.cy - anchor.cy
    dist = math.hypot(dx, dy)
    if rel == "next to":
        return dist <= 48.0
    if rel in DIRECTIONS:
        ux, uy = DIRECTIONS[rel]
        along = dx * ux + dy * uy
        across = abs(dx * uy - dy * ux)
        return along > 15.0 and across < along and dist <= 90.0
    return False
