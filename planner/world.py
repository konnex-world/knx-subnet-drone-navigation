"""City scenes: buildings (obstacles) and open lots (parks, parking lots...).

Copied from knx-subnet-drone-navigation template/navsim (protocol v2) and extended for protocol v3.

Two sources share one format:
  * procedural scenes (`generate_scene`, protocol v2): axis-aligned boxes, cx/cy/sx/sy only;
  * real districts from OpenStreetMap (`template.navsim.osm`, protocol v3 draft): every landmark
    additionally carries `poly` (footprint polygon, metres, CCW) and `anchor` (an interior point).
    cx/cy/sx/sy stay the polygon's bounding box, so v2 code still sees a conservative box.
Optional fields are omitted from `to_dict()` when unset, so v2 scenes serialize exactly as before.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from planner import geom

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

# Kinds that only occur in real (OSM) districts. Kept out of BUILDING_KINDS / OPEN_KINDS so the
# procedural generator (and its random stream) is unchanged.
EXTRA_BUILDING_KINDS = (
    "building", "high-rise", "office building", "house", "university", "museum", "theatre", "train station",
    "town hall", "government building", "grandstand", "tower", "store", "place of worship",
)
EXTRA_OPEN_KINDS = ("sports field", "playground", "stadium grounds")
# Derived classes: defined by geometry, not by a tag, so they are always truthful.
HIGH_RISE_M = 60.0


def kind_matches(lm: "Landmark", kind: str) -> bool:
    """Does landmark `lm` belong to class `kind`? "building" = any building, "high-rise" = any
    building at least HIGH_RISE_M tall (whatever its tagged type), "place of worship" includes
    churches; other kinds are exact."""
    if kind == "building":
        return lm.obstacle
    if kind == "high-rise":
        return lm.obstacle and lm.height >= HIGH_RISE_M
    if kind == "place of worship":  # a church is a place of worship too
        return lm.kind in ("place of worship", "church")
    return lm.kind == kind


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
    # --- optional (OSM scenes); None for procedural boxes
    poly: list[list[float]] | None = None  # footprint, [[x, y], ...] CCW, not closed
    anchor: list[float] | None = None  # interior point [x, y]: roof / landing goals go here
    name: str | None = None  # OSM name, informational
    osm: str | None = None  # "way/123" / "relation/45": provenance for ODbL attribution
    edge: bool | None = None  # cut by the scene border (protocol v3): obstacle only, never a target or anchor

    def box(self) -> tuple[float, float, float, float, float]:
        return (self.cx - self.sx / 2, self.cx + self.sx / 2, self.cy - self.sy / 2, self.cy + self.sy / 2, self.height)

    @property
    def ax(self) -> float:
        return self.anchor[0] if self.anchor else self.cx

    @property
    def ay(self) -> float:
        return self.anchor[1] if self.anchor else self.cy

    def contains_xy(self, x: float, y: float, margin: float = 0.0) -> bool:
        if not (abs(x - self.cx) <= self.sx / 2 + margin and abs(y - self.cy) <= self.sy / 2 + margin):
            return False
        if self.poly:
            return geom.dist_point_poly(x, y, self.poly) <= margin
        return True

    def dist_xy(self, x: float, y: float) -> float:
        """Horizontal distance from (x, y) to the footprint (0 inside)."""
        if self.poly:
            return geom.dist_point_poly(x, y, self.poly)
        dx = max(abs(x - self.cx) - self.sx / 2, 0.0)
        dy = max(abs(y - self.cy) - self.sy / 2, 0.0)
        return math.hypot(dx, dy)

    def extent(self, ux: float, uy: float) -> float:
        """Distance from the anchor to the far edge of the footprint along unit direction (ux, uy)."""
        if self.poly:
            return geom.ray_exit(self.poly, self.ax, self.ay, ux, uy)
        return self.sx / 2 if ux else self.sy / 2

    def gap(self, other: "Landmark") -> float:
        """Footprint-to-footprint distance (polygons) or bounding-box gap."""
        bx = max(abs(self.cx - other.cx) - (self.sx + other.sx) / 2, 0.0)
        by = max(abs(self.cy - other.cy) - (self.sy + other.sy) / 2, 0.0)
        g = math.hypot(bx, by)
        if self.poly and other.poly and g < 200.0:
            return geom.gap(self.poly, other.poly)
        return g


@dataclass
class Scene:
    seed: int
    landmarks: list[Landmark] = field(default_factory=list)
    start: tuple[float, float, float] = (0.0, 0.0, 1.0)
    area_half: float = AREA_HALF  # scene spans [-area_half, area_half] in x and y
    source: str | None = None  # None = procedural; "osm:<district>" for OpenStreetMap scenes
    attribution: str | None = None
    cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)  # derived data, not serialized

    @property
    def buildings(self) -> list[Landmark]:
        return [lm for lm in self.landmarks if lm.obstacle]

    def by_id(self, lid: str) -> Landmark | None:
        for lm in self.landmarks:
            if lm.id == lid:
                return lm
        return None

    @property
    def max_height(self) -> float:
        return max((lm.height for lm in self.landmarks if lm.obstacle), default=0.0)

    def to_dict(self) -> dict[str, Any]:
        lms = []
        for lm in self.landmarks:
            d = {k: v for k, v in asdict(lm).items() if k not in _OPTIONAL or v is not None}
            d.update(cx=round(lm.cx, 2), cy=round(lm.cy, 2), sx=round(lm.sx, 2), sy=round(lm.sy, 2),
                     height=round(lm.height, 2))
            if lm.poly:
                d["poly"] = geom.rounded(lm.poly)
            if lm.anchor:
                d["anchor"] = [round(lm.anchor[0], 2), round(lm.anchor[1], 2)]
            lms.append(d)
        out: dict[str, Any] = {"seed": self.seed, "area_half": self.area_half,
                               "start": [round(v, 2) for v in self.start], "landmarks": lms}
        if self.source:
            out["source"] = self.source
        if self.attribution:
            out["attribution"] = self.attribution
        return out

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Scene":
        lms = []
        for x in d.get("landmarks", []):
            poly = x.get("poly")
            anchor = x.get("anchor")
            lms.append(Landmark(
                id=str(x["id"]), kind=str(x["kind"]), color=x.get("color"), cx=float(x["cx"]), cy=float(x["cy"]),
                sx=float(x["sx"]), sy=float(x["sy"]), height=float(x["height"]), obstacle=bool(x["obstacle"]),
                poly=[[float(p[0]), float(p[1])] for p in poly] if poly else None,
                anchor=[float(anchor[0]), float(anchor[1])] if anchor else None,
                name=x.get("name"), osm=x.get("osm"), edge=bool(x["edge"]) if x.get("edge") else None,
            ))
        st = d.get("start") or [0.0, 0.0, 1.0]
        return Scene(seed=int(d.get("seed", 0)), landmarks=lms, start=(float(st[0]), float(st[1]), float(st[2])),
                     area_half=float(d.get("area_half", AREA_HALF)), source=d.get("source"),
                     attribution=d.get("attribution"))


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


_OPTIONAL = ("poly", "anchor", "name", "osm", "edge")

# ------------------------------------------------------------------ spatial relations
DIRECTIONS = {"north": (0.0, 1.0), "south": (0.0, -1.0), "east": (1.0, 0.0), "west": (-1.0, 0.0)}
NEXT_TO_GAP_M = 20.0  # polygon scenes: footprints at most this far apart
DIR_OUT_M = 5.0  # polygon scenes: target anchor beyond the anchor's footprint edge by this much
DIR_MAX_GAP_M = 120.0


def relation_holds(target: Landmark, anchor: Landmark, rel: str) -> bool:
    if target.poly and anchor.poly:
        return _relation_holds_poly(target, anchor, rel)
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


def _relation_holds_poly(target: Landmark, anchor: Landmark, rel: str) -> bool:
    """Real districts: big parks / long blocks make centre distances meaningless, so relations are
    measured between footprints. "next to": footprints within NEXT_TO_GAP_M. "<dir> of": the
    target's anchor lies beyond the anchor footprint's far edge in that direction, inside a 45-degree
    cone, and the footprints are at most DIR_MAX_GAP_M apart."""
    bx = max(abs(target.cx - anchor.cx) - (target.sx + anchor.sx) / 2, 0.0)
    by = max(abs(target.cy - anchor.cy) - (target.sy + anchor.sy) / 2, 0.0)
    bgap = math.hypot(bx, by)  # lower bound of the footprint gap
    if rel == "next to":
        return bgap <= NEXT_TO_GAP_M and target.gap(anchor) <= NEXT_TO_GAP_M
    if rel in DIRECTIONS:
        if bgap > DIR_MAX_GAP_M:
            return False
        ux, uy = DIRECTIONS[rel]
        dx, dy = target.ax - anchor.ax, target.ay - anchor.ay
        along = dx * ux + dy * uy
        across = abs(dx * uy - dy * ux)
        if along - anchor.extent(ux, uy) <= DIR_OUT_M or across >= along:
            return False
        return target.gap(anchor) <= DIR_MAX_GAP_M
    return False
