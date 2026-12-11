"""Real city districts from OpenStreetMap -> navsim scenes (+ extra layers for rendering).

Data (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright). Every scene
built here carries `attribution`; show it wherever the scene or a picture of it is shown.

Pipeline (`tools/osm_fetch.py` downloads, this module converts, `tools/osm_build.py` runs tasks):
  1. raw Overpass JSON (`out geom`) for a ~600 x 600 m square around a district centre;
  2. local metric projection (x east, y north, metres, origin = district centre);
  3. buildings: footprint polygon (multipolygons: one landmark per outer ring), height from
     `height` -> `building:levels` x 3.2 m -> a per-type estimate (height_src says which), tallest
     `building:part` wins; type from building/amenity/tourism/shop/office tags of the building and of
     POI nodes inside it (and amenity campuses around it); colour only from `building:colour`;
  4. open lots (parks, pitches, parking lots, squares, playgrounds, stadium grounds) as non-obstacle
     landmarks with an interior anchor point;
  5. render-only layers: roads, railways, water, green areas, building parts, roof colours;
  6. clip everything to the square, simplify outlines (Douglas-Peucker 0.3 m).

Collision model (planner and simulator agree on it): each building is a vertical prism over its outer
footprint, from the ground to its *tallest* part. Courtyards (inner rings) and setbacks are treated
as solid, which is conservative: a drone never passes through something the renderer shows as solid.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from planner import geom
from planner.world import Landmark, Scene

ATTRIBUTION = "© OpenStreetMap contributors (ODbL 1.0)"
LEVEL_M = 3.2

DISTRICTS: dict[str, dict[str, Any]] = {
    # ~600 x 600 m squares, inland (natural=coastline is not handled; rivers and canals are fine)
    "manhattan-midtown": {"lat": 40.75360, "lon": -73.98320, "half": 300.0, "city": "New York",
                          "title": "New York, Midtown (Bryant Park)"},
    "berlin-mitte": {"lat": 52.52050, "lon": 13.40650, "half": 300.0, "city": "Berlin",
                     "title": "Berlin, Mitte (Alexanderplatz - Spree)"},
    "hamburg-st-pauli": {"lat": 53.55500, "lon": 9.96900, "half": 300.0, "city": "Hamburg",
                         "title": "Hamburg, St. Pauli (Millerntor stadium)"},
    "paris-opera": {"lat": 48.87200, "lon": 2.33160, "half": 300.0, "city": "Paris",
                    "title": "Paris, Opera (Palais Garnier)"},
    "london-kings-cross": {"lat": 51.53150, "lon": -0.12400, "half": 300.0, "city": "London",
                           "title": "London, King's Cross - St Pancras"},
    "tokyo-shinjuku": {"lat": 35.69000, "lon": 139.69400, "half": 300.0, "city": "Tokyo",
                       "title": "Tokyo, West Shinjuku towers"},
    "chicago-loop": {"lat": 41.88100, "lon": -87.62900, "half": 300.0, "city": "Chicago",
                     "title": "Chicago, the Loop"},
    "madrid-sol": {"lat": 40.41680, "lon": -3.70380, "half": 300.0, "city": "Madrid",
                   "title": "Madrid, Puerta del Sol"},
    "vienna-innere-stadt": {"lat": 48.20850, "lon": 16.37300, "half": 300.0, "city": "Vienna",
                            "title": "Vienna, Innere Stadt (St. Stephen's)"},
    "prague-old-town": {"lat": 50.08750, "lon": 14.42130, "half": 300.0, "city": "Prague",
                        "title": "Prague, Old Town Square"},
    "munich-marienplatz": {"lat": 48.13740, "lon": 11.57550, "half": 300.0, "city": "Munich",
                           "title": "Munich, Marienplatz"},
    "toronto-downtown": {"lat": 43.64800, "lon": -79.38100, "half": 300.0, "city": "Toronto",
                         "title": "Toronto, Financial District"},
    "warsaw-centrum": {"lat": 52.23180, "lon": 21.00600, "half": 300.0, "city": "Warsaw",
                       "title": "Warsaw, Centrum (Palace of Culture)"},
    "barcelona-eixample": {"lat": 41.39170, "lon": 2.16500, "half": 300.0, "city": "Barcelona",
                           "title": "Barcelona, Eixample (Passeig de Gracia)"},
    "frankfurt-bankenviertel": {"lat": 50.11200, "lon": 8.67200, "half": 300.0, "city": "Frankfurt",
                                "title": "Frankfurt, Bankenviertel"},
    "milan-duomo": {"lat": 45.46420, "lon": 9.19000, "half": 300.0, "city": "Milan",
                    "title": "Milan, Duomo"},
}


# ------------------------------------------------------------------ projection
def _m_per_deg(lat: float) -> tuple[float, float]:
    p = math.radians(lat)
    mlat = 111132.954 - 559.822 * math.cos(2 * p) + 1.175 * math.cos(4 * p)
    mlon = 111412.84 * math.cos(p) - 93.5 * math.cos(3 * p)
    return mlat, mlon


def bbox_latlon(lat: float, lon: float, half_m: float) -> tuple[float, float, float, float]:
    """(south, west, north, east) of a square of half-size half_m metres."""
    mlat, mlon = _m_per_deg(lat)
    return lat - half_m / mlat, lon - half_m / mlon, lat + half_m / mlat, lon + half_m / mlon


class Projector:
    def __init__(self, lat0: float, lon0: float) -> None:
        self.lat0, self.lon0 = lat0, lon0
        self.mlat, self.mlon = _m_per_deg(lat0)

    def xy(self, lat: float, lon: float) -> list[float]:
        return [(lon - self.lon0) * self.mlon, (lat - self.lat0) * self.mlat]


# ------------------------------------------------------------------ tag parsing
_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


def parse_length(v: Any) -> float | None:
    """'12', '12 m', '12.5m', '12,5', '40\\'', '40 ft', '12;15' (-> max), '12\\'6"' -> metres."""
    if v is None:
        return None
    s = str(v).strip().lower()
    if not s:
        return None
    vals = []
    for part in s.split(";"):
        part = part.strip()
        feet = re.match(r"^(\d+(?:\.\d+)?)\s*(?:'|ft|feet)\s*(?:(\d+(?:\.\d+)?)\s*(?:\"|in))?$", part)
        if feet:
            vals.append(float(feet.group(1)) * 0.3048 + float(feet.group(2) or 0) * 0.0254)
            continue
        m = _NUM.search(part)
        if m:
            vals.append(float(m.group(0).replace(",", ".")))
    vals = [x for x in vals if math.isfinite(x) and 0 <= x < 1000]
    return max(vals) if vals else None


def parse_levels(v: Any) -> float | None:
    x = parse_length(v)
    return x if x is not None and x < 200 else None


_NAMED = {
    # CSS names that occur in building:colour, mapped to RGB
    "white": (255, 255, 255), "snow": (255, 250, 250), "ivory": (255, 255, 240), "beige": (245, 245, 220),
    "linen": (250, 240, 230), "cornsilk": (255, 248, 220), "wheat": (245, 222, 179), "tan": (210, 180, 140),
    "grey": (128, 128, 128), "gray": (128, 128, 128), "silver": (192, 192, 192), "lightgrey": (211, 211, 211),
    "lightgray": (211, 211, 211), "darkgrey": (169, 169, 169), "darkgray": (169, 169, 169), "dimgray": (105, 105, 105),
    "dimgrey": (105, 105, 105), "gainsboro": (220, 220, 220), "lightslategrey": (119, 136, 153),
    "lightslategray": (119, 136, 153), "slategray": (112, 128, 144), "slategrey": (112, 128, 144),
    "black": (20, 20, 20), "red": (200, 40, 40), "darkred": (139, 0, 0), "firebrick": (178, 34, 34),
    "maroon": (128, 0, 0), "brown": (139, 69, 19), "saddlebrown": (139, 69, 19), "sienna": (160, 82, 45),
    "chocolate": (210, 105, 30), "orange": (255, 165, 0), "yellow": (255, 215, 0), "gold": (255, 215, 0),
    "khaki": (240, 230, 140), "green": (0, 128, 0), "darkgreen": (0, 100, 0), "olive": (128, 128, 0),
    "blue": (0, 0, 255), "navy": (0, 0, 128), "lightblue": (173, 216, 230), "skyblue": (135, 206, 235),
    "steelblue": (70, 130, 180), "pink": (255, 192, 203), "salmon": (250, 128, 114), "brick": (165, 72, 52),
    "sandybrown": (244, 164, 96), "peru": (205, 133, 63), "rosybrown": (188, 143, 143), "teal": (0, 128, 128),
}
# Prototype RGB per navsim colour word. A colour is assigned only when the tag is close to one of
# them; ambiguous hues (dull tan, pink...) stay unnamed rather than guessed.
_PROTO = {
    "white": [(240, 240, 240), (245, 240, 225), (230, 225, 210)],
    "gray": [(128, 128, 128), (170, 170, 170), (100, 105, 110), (192, 192, 192)],
    "black": [(30, 30, 30), (55, 55, 60)],
    "red": [(190, 45, 40), (165, 60, 45), (200, 95, 50)],
    "brown": [(120, 75, 45), (140, 90, 60), (100, 65, 40)],
    "yellow": [(230, 195, 60), (240, 215, 120)],
    "green": [(60, 140, 70), (40, 100, 50), (120, 160, 110)],
    "blue": [(50, 80, 190), (70, 120, 180), (60, 90, 140)],
}
_MAX_COLOR_DIST = 40.0


def parse_rgb(v: Any) -> tuple[int, int, int] | None:
    if not v:
        return None
    s = str(v).strip().lower().replace(" ", "")
    m = re.fullmatch(r"#?([0-9a-f]{6})", s)
    if m:
        h = m.group(1)
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    m = re.fullmatch(r"#([0-9a-f]{3})", s)
    if m:
        h = m.group(1)
        return int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16)
    return _NAMED.get(s.replace("_", "").replace("-", ""))


def rgb_hex(rgb: tuple[int, int, int] | None) -> str | None:
    return None if rgb is None else "#%02x%02x%02x" % rgb


def colour_word(rgb: tuple[int, int, int] | None) -> str | None:
    if rgb is None:
        return None
    best, bd = None, 1e9
    for word, protos in _PROTO.items():
        for p in protos:
            d = math.dist(rgb, p)
            if d < bd:
                best, bd = word, d
    return best if bd <= _MAX_COLOR_DIST else None


# ------------------------------------------------------------------ classification
_BUILDING_VALUE = {
    "hospital": "hospital", "school": "school", "kindergarten": "school", "university": "university",
    "college": "university", "church": "church", "cathedral": "church", "chapel": "church", "basilica": "church",
    "mosque": "place of worship", "synagogue": "place of worship", "temple": "place of worship",
    "shrine": "place of worship", "hotel": "hotel", "office": "office building", "apartments": "apartment block",
    "residential": "apartment block", "dormitory": "apartment block", "house": "house", "detached": "house",
    "semidetached_house": "house", "terrace": "house", "bungalow": "house", "warehouse": "warehouse",
    "industrial": "warehouse", "retail": "store", "supermarket": "store", "kiosk": "store",
    "train_station": "train station", "transportation": "train station", "stadium": "grandstand",
    "grandstand": "grandstand", "fire_station": "fire station", "police": "police station",
    "government": "government building", "townhall": "town hall", "parking": "parking garage",
    "library": "library", "museum": "museum", "tower": "tower",
}
_AMENITY = {
    "hospital": "hospital", "school": "school", "university": "university", "college": "university",
    "police": "police station", "fire_station": "fire station", "library": "library", "townhall": "town hall",
    "theatre": "theatre", "courthouse": "government building",
}
SKIP_BUILDINGS = {"roof", "carport", "no", "construction_site", "ruins", "collapsed", "canopy", "bridge"}


def _kind_from_tags(t: dict[str, str]) -> str | None:
    if t.get("man_made") in ("tower", "communications_tower", "mast") or t.get("building") == "tower":
        return "tower"
    if t.get("healthcare") == "hospital":
        return "hospital"
    a = t.get("amenity")
    if a == "place_of_worship":
        return "church" if t.get("religion", "christian") == "christian" else "place of worship"
    if a == "parking" and (t.get("parking") in ("multi-storey", "multistorey") or "building" in t):
        return "parking garage"
    if a in _AMENITY:
        return _AMENITY[a]
    if t.get("tourism") in ("hotel", "hostel", "motel"):
        return "hotel"
    if t.get("tourism") in ("museum", "gallery"):
        return "museum"
    if t.get("shop") in ("mall", "department_store"):
        return "shopping mall"
    b = t.get("building")
    if b in _BUILDING_VALUE:
        return _BUILDING_VALUE[b]
    return None


# POI priority when several POIs sit inside one building (strongest civic use first)
_POI_RANK = ["hospital", "fire station", "police station", "church", "place of worship", "school", "university",
             "library", "museum", "town hall", "government building", "train station", "hotel", "theatre",
             "shopping mall", "parking garage", "office building"]


def classify_building(tags: dict[str, str], pois: list[dict[str, str]], campus: str | None,
                      height: float | None, area: float) -> str:
    own = _kind_from_tags(tags)
    # a POI tag beats a vague own value (commercial/yes) and the generic office/apartment/store values
    poi_kinds = []
    for p in pois:
        k = _kind_from_tags(p)
        if k is None and "office" in p:
            k = "office building"
        if k:
            poi_kinds.append(k)
    poi = min(poi_kinds, key=lambda k: _POI_RANK.index(k) if k in _POI_RANK else 99, default=None)
    kind = own
    if poi and (own is None or (own in ("office building", "apartment block", "store")
                                and poi in _POI_RANK[:_POI_RANK.index("shopping mall") + 1])):
        kind = poi
    if kind is None and campus:
        kind = campus
    if kind == "office building" and height is not None and height >= 45.0:
        kind = "office tower"
    if kind == "apartment block" and height is not None and height < 9.0:
        kind = "house"
    if kind == "store" and area >= 4000.0:
        kind = "shopping mall"
    return kind or "building"


_EST_HEIGHT = {"house": 7.0, "apartment block": 15.0, "store": 8.0, "warehouse": 9.0, "grandstand": 14.0,
               "church": 20.0, "train station": 12.0, "parking garage": 12.0}


def classify_open(t: dict[str, str], area: float) -> str | None:
    if "building" in t:
        return None
    le = t.get("leisure")
    if le == "pitch" and area >= 150:
        return "soccer field" if "soccer" in t.get("sport", "") else "sports field"
    if le == "stadium":
        return "stadium grounds"
    if le == "playground" and area >= 150:
        return "playground"
    if le == "park" and area >= 400:
        return "park"
    if le == "garden" and area >= 1500 and t.get("access") not in ("private", "no") and t.get("garden:type") != "residential":
        return "park"
    if t.get("amenity") == "parking" and t.get("parking", "surface") == "surface" and area >= 300:
        return "parking lot"
    if (t.get("place") == "square" or (t.get("highway") == "pedestrian" and t.get("area") == "yes")
            or t.get("area:highway") == "pedestrian") and area >= 800:
        return "plaza"
    return None


def area_layer(t: dict[str, str]) -> str | None:
    """Render-only fill type for an area."""
    if t.get("natural") == "water" or "water" in t or t.get("waterway") == "riverbank" or \
            t.get("landuse") in ("basin", "reservoir") or t.get("amenity") == "fountain":
        return "water"
    if t.get("leisure") in ("pitch", "track"):
        return "pitch"
    if t.get("leisure") in ("park", "garden", "dog_park") or t.get("landuse") in (
            "grass", "village_green", "recreation_ground", "meadow", "flowerbed", "forest", "cemetery",
            "allotments") or t.get("natural") in ("wood", "scrub", "grassland", "heath"):
        return "green"
    if t.get("leisure") == "playground":
        return "playground"
    if t.get("amenity") == "parking" and "building" not in t:
        return "parking"
    if t.get("place") == "square" or (t.get("highway") in ("pedestrian", "footway") and t.get("area") == "yes") \
            or t.get("area:highway") in ("pedestrian", "footway"):
        return "plaza"
    if t.get("natural") == "sand" or t.get("leisure") == "stadium":
        return "sand" if t.get("natural") == "sand" else None
    return None


ROAD_W = {"motorway": 14, "trunk": 13, "primary": 12, "secondary": 10, "tertiary": 8, "unclassified": 6,
          "residential": 6, "living_street": 5, "service": 4, "pedestrian": 5, "footway": 2, "path": 1.6,
          "cycleway": 2, "steps": 2, "track": 3}
START_ROADS = {"primary", "secondary", "tertiary", "residential", "unclassified", "living_street", "pedestrian"}


# ------------------------------------------------------------------ geometry assembly
def _way_pts(el: dict[str, Any], proj: Projector) -> list[list[float]]:
    return [proj.xy(g["lat"], g["lon"]) for g in el.get("geometry") or [] if g]


def _is_closed(el: dict[str, Any]) -> bool:
    n = el.get("nodes") or []
    if n:
        return len(n) >= 4 and n[0] == n[-1]
    g = el.get("geometry") or []
    return len(g) >= 4 and g[0] == g[-1]


def _assemble(segments: list[list[list[float]]]) -> list[list[list[float]]]:
    """Join way pieces end to end into closed rings (multipolygon members)."""
    segs = [s[:] for s in segments if len(s) >= 2]
    rings: list[list[list[float]]] = []

    def same(a, b):
        return abs(a[0] - b[0]) < 1e-3 and abs(a[1] - b[1]) < 1e-3

    while segs:
        cur = segs.pop(0)
        changed = True
        while not same(cur[0], cur[-1]) and changed:
            changed = False
            for i, s in enumerate(segs):
                if same(cur[-1], s[0]):
                    cur += s[1:]
                elif same(cur[-1], s[-1]):
                    cur += s[::-1][1:]
                elif same(cur[0], s[-1]):
                    cur = s + cur[1:]
                elif same(cur[0], s[0]):
                    cur = s[::-1] + cur[1:]
                else:
                    continue
                segs.pop(i)
                changed = True
                break
        if same(cur[0], cur[-1]) and len(cur) >= 4:
            rings.append(cur[:-1])
    return rings


def _polygons(el: dict[str, Any], proj: Projector) -> list[tuple[list[list[float]], list[list[list[float]]]]]:
    """[(outer, [holes...]), ...] for a closed way or a multipolygon relation."""
    if el["type"] == "way":
        if not _is_closed(el):
            return []
        ring = geom.normalize(_way_pts(el, proj))
        return [(ring, [])] if len(ring) >= 3 else []
    if el["type"] != "relation" or el.get("tags", {}).get("type") not in ("multipolygon", "building"):
        return []
    outs, ins = [], []
    for m in el.get("members") or []:
        if m.get("type") != "way" or not m.get("geometry"):
            continue
        pts = [proj.xy(g["lat"], g["lon"]) for g in m["geometry"] if g]
        (ins if m.get("role") == "inner" else outs).append(pts)
    outers = [geom.normalize(r) for r in _assemble(outs)]
    inners = [geom.normalize(r) for r in _assemble(ins)]
    res = []
    for o in outers:
        if len(o) < 3:
            continue
        hs = [h for h in inners if len(h) >= 3 and geom.point_in_poly(h[0][0], h[0][1], o)]
        res.append((o, hs))
    return res


# ------------------------------------------------------------------ conversion
def load_overpass(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def convert(data: dict[str, Any], district: str) -> dict[str, Any]:
    """Raw Overpass JSON -> {"scene": Scene dict (start unset), "starts": [...], "layers": {...}, "stats": {...}}."""
    d = DISTRICTS[district]
    half = float(d["half"])
    proj = Projector(d["lat"], d["lon"])
    lim = (-half, half, -half, half)
    els = data.get("elements", [])

    def clip(poly):
        return geom.clip_poly_rect(poly, *lim)

    # --- POI nodes and amenity campuses (hospital/school/university grounds)
    pois = []
    for el in els:
        if el["type"] == "node" and el.get("tags"):
            x, y = proj.xy(el["lat"], el["lon"])
            pois.append((x, y, el["tags"]))
    campuses = []
    for el in els:
        t = el.get("tags") or {}
        if "building" in t or t.get("amenity") not in ("hospital", "school", "university", "college"):
            continue
        for outer, _h in _polygons(el, proj):
            campuses.append((outer, geom.bbox(outer), _AMENITY[t["amenity"]]))

    # --- building parts (heights for render + the tallest one for collisions)
    parts = []
    for el in els:
        t = el.get("tags") or {}
        if "building:part" not in t or t.get("building:part") in ("no",):
            continue
        for outer, _h in _polygons(el, proj):
            h = parse_length(t.get("height"))
            if h is None and parse_levels(t.get("building:levels")) is not None:
                h = parse_levels(t.get("building:levels")) * LEVEL_M
            mh = parse_length(t.get("min_height"))
            if mh is None and parse_levels(t.get("building:min_level")) is not None:
                mh = parse_levels(t.get("building:min_level")) * LEVEL_M
            parts.append({"poly": outer, "bbox": geom.bbox(outer), "h": h, "min_h": mh or 0.0,
                          "colour": rgb_hex(parse_rgb(t.get("building:colour"))),
                          "roof": rgb_hex(parse_rgb(t.get("roof:colour")))})

    # --- buildings
    raw_b = []
    for el in els:
        t = el.get("tags") or {}
        b = t.get("building")
        if b is None and t.get("man_made") not in ("tower", "communications_tower"):
            continue
        if b in SKIP_BUILDINGS or t.get("location") == "underground" or (parse_length(t.get("layer")) or 0) < 0 \
                or str(t.get("layer", "")).startswith("-"):
            continue
        for k, (outer, holes) in enumerate(_polygons(el, proj)):
            raw_b.append((f"{el['type']}/{el['id']}" + (f"#{k}" if k else ""), t, outer, holes))
    raw_b.sort(key=lambda r: (r[0].split("/")[0], int(r[0].split("/")[1].split("#")[0]), r[0]))

    buildings: list[Landmark] = []
    bviz: dict[str, Any] = {}
    stats: dict[str, Any] = {"height_src": {}, "kinds": {}, "colour": 0, "roof_colour": 0, "parts": 0}
    for osm_id, t, outer, holes in raw_b:
        full_area = abs(geom.area(outer))
        if full_area < 15.0:
            continue
        poly = clip(outer)
        if len(poly) < 3:
            continue
        a = abs(geom.area(poly))
        if a < 15.0 or (a < 0.3 * full_area and a < 200.0):
            continue
        poly = geom.normalize(geom.simplify(poly, 0.3))
        if len(poly) < 3:
            continue
        x0, x1, y0, y1 = geom.bbox(poly)
        h = parse_length(t.get("height"))
        src = "height"
        if h is None and parse_levels(t.get("building:levels")) is not None:
            h = parse_levels(t.get("building:levels")) * LEVEL_M + (parse_levels(t.get("roof:levels")) or 0) * LEVEL_M * 0.5
            src = "levels"
        my_parts = []
        for p in parts:
            px0, px1, py0, py1 = p["bbox"]
            if px1 < x0 or px0 > x1 or py1 < y0 or py0 > y1:
                continue
            c = geom.centroid(p["poly"])
            if geom.point_in_poly(c[0], c[1], outer):
                my_parts.append(p)
        part_h = max((p["h"] for p in my_parts if p["h"] is not None), default=None)
        anchor = geom.interior_point(poly)
        inside = [pt for (px, py, pt) in pois if x0 <= px <= x1 and y0 <= py <= y1 and geom.point_in_poly(px, py, poly)]
        campus = next((k for (cp, cb, k) in campuses if cb[0] <= anchor[0] <= cb[1] and cb[2] <= anchor[1] <= cb[3]
                       and geom.point_in_poly(anchor[0], anchor[1], cp)), None)
        kind = classify_building(t, inside, campus, h if h is not None else part_h, a)
        own_h = h
        if h is None and part_h is None:
            h, src = _EST_HEIGHT.get(kind, 10.0), "estimate"
            if t.get("building") in ("garage", "garages", "shed", "hut", "kiosk", "service", "toilets", "container"):
                h = 3.5
            if t.get("building") == "grandstand":
                h = 14.0
        elif part_h is not None and (h is None or part_h > h):
            h, src = part_h, "parts"
        h = max(2.5, min(float(h), 600.0))
        if kind == "office building" and h >= 45.0:
            kind = "office tower"
        rgb = parse_rgb(t.get("building:colour"))
        lm = Landmark(id="", kind=kind, color=colour_word(rgb), cx=(x0 + x1) / 2, cy=(y0 + y1) / 2,
                      sx=x1 - x0, sy=y1 - y0, height=round(h, 1), obstacle=True, poly=poly,
                      anchor=[anchor[0], anchor[1]], name=t.get("name"), osm=osm_id.split("#")[0])
        buildings.append(lm)
        stats["height_src"][src] = stats["height_src"].get(src, 0) + 1
        stats["colour"] += rgb is not None
        stats["roof_colour"] += parse_rgb(t.get("roof:colour")) is not None
        cl_holes = [geom.rounded(hh) for hh in (geom.normalize(geom.simplify(clip(x), 0.3)) for x in holes) if len(hh) >= 3]
        vparts = []
        for p in my_parts:
            pp = clip(p["poly"])
            if len(pp) >= 3 and p["h"] is not None:
                vparts.append({"poly": geom.rounded(geom.simplify(pp, 0.3)), "h": round(p["h"], 1),
                               "min_h": round(p["min_h"], 1), "colour": p["colour"], "roof": p["roof"]})
        stats["parts"] += len(vparts)
        bviz[osm_id] = {"holes": cl_holes, "parts": vparts, "facade": rgb_hex(rgb),
                        "own_h": round(own_h if own_h is not None else (h if part_h is None else min(h, 10.0)), 1),
                        "roof": rgb_hex(parse_rgb(t.get("roof:colour"))), "height_src": src,
                        "building": t.get("building")}

    # --- open lots + render areas
    opens: list[Landmark] = []
    areas = []
    for el in els:
        t = el.get("tags") or {}
        if "building" in t or "building:part" in t:
            continue
        for outer, holes in _polygons(el, proj):
            poly = clip(outer)
            if len(poly) < 3:
                continue
            a = abs(geom.area(poly))
            lay = area_layer(t)
            if lay:
                areas.append({"type": lay, "poly": geom.rounded(geom.simplify(poly, 0.5)),
                              "holes": [geom.rounded(c) for c in (clip(hh) for hh in holes) if len(c) >= 3],
                              "osm": f"{el['type']}/{el['id']}"})
            kind = classify_open(t, a)
            if kind:
                poly = geom.normalize(geom.simplify(poly, 0.5))
                x0, x1, y0, y1 = geom.bbox(poly)
                anchor = geom.interior_point(poly)
                opens.append(Landmark(id="", kind=kind, color=None, cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, sx=x1 - x0,
                                      sy=y1 - y0, height=0.0, obstacle=False, poly=poly,
                                      anchor=[anchor[0], anchor[1]], name=t.get("name"),
                                      osm=f"{el['type']}/{el['id']}"))

    # --- roads / rails / rivers as lines
    roads, rails, rivers = [], [], []
    for el in els:
        t = el.get("tags") or {}
        if el["type"] != "way":
            continue
        hw = t.get("highway")
        tunnel = t.get("tunnel") in ("yes", "building_passage") or str(t.get("layer", "0")).startswith("-")
        pts = _way_pts(el, proj)
        if hw in ROAD_W and t.get("area") != "yes" and not tunnel:
            for piece in geom.clip_line_rect(pts, *lim):
                roads.append({"cls": hw, "w": ROAD_W[hw], "pts": geom.rounded(geom.simplify(piece, 0.6, closed=False), 1),
                              "bridge": t.get("bridge") == "yes"})
        elif t.get("railway") in ("rail", "light_rail", "tram", "subway") and not tunnel:
            for piece in geom.clip_line_rect(pts, *lim):
                rails.append({"cls": t["railway"], "pts": geom.rounded(geom.simplify(piece, 0.6, closed=False), 1),
                              "bridge": t.get("bridge") in ("yes", "viaduct")})
        elif t.get("waterway") in ("river", "canal", "stream") and not tunnel:
            for piece in geom.clip_line_rect(pts, *lim):
                rivers.append({"cls": t["waterway"], "pts": geom.rounded(piece, 1)})

    # --- ids: buildings B001.. then open lots L001.. (OSM id order: stable across runs)
    for i, lm in enumerate(buildings):
        old = lm.osm
        lm.id = f"B{i + 1:03d}"
        bviz[lm.id] = bviz.pop(next(k for k in bviz if k == old or k.startswith(old + "#")))
    opens.sort(key=lambda lm: (lm.osm.split("/")[0], int(lm.osm.split("/")[1])))
    for i, lm in enumerate(opens):
        lm.id = f"L{i + 1:03d}"

    landmarks = buildings + opens
    for lm in landmarks:
        stats["kinds"][lm.kind] = stats["kinds"].get(lm.kind, 0) + 1
    stats.update(buildings=len(buildings), open_lots=len(opens),
                 typed=sum(1 for lm in buildings if lm.kind not in ("building",)),
                 coloured=sum(1 for lm in buildings if lm.color), named=sum(1 for lm in landmarks if lm.name),
                 roads=len(roads), areas=len(areas), max_height=max((lm.height for lm in buildings), default=0))

    scene = Scene(seed=0, landmarks=landmarks, start=(0.0, 0.0, 1.0), area_half=half, source=f"osm:{district}",
                  attribution=ATTRIBUTION)
    starts = _start_candidates(scene, roads, half)
    return {"district": district, "title": d["title"], "center": [d["lat"], d["lon"]], "half": half,
            "scene": scene.to_dict(), "starts": starts,
            "layers": {"buildings": bviz, "areas": areas, "roads": roads, "rails": rails, "rivers": rivers},
            "stats": stats, "attribution": ATTRIBUTION,
            "fetched": (data.get("_konnex") or {}).get("fetched")}


def _start_candidates(scene: Scene, roads: list[dict[str, Any]], half: float) -> list[list[float]]:
    """One take-off point per corner: a street vertex near the corner, >= 8 m from every building."""
    pts = []
    for r in roads:
        if r["cls"] not in START_ROADS:
            continue
        for a, b in zip(r["pts"], r["pts"][1:]):  # densify: long straight segments have no inner vertices
            n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) // 10))
            for k in range(n):
                p = [a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n]
                if abs(p[0]) <= half - 15 and abs(p[1]) <= half - 15:
                    pts.append(p)

    def free(p: list[float]) -> bool:
        return all(lm.dist_xy(p[0], p[1]) >= 8.0 for lm in scene.buildings
                   if abs(lm.cx - p[0]) < lm.sx / 2 + 10 and abs(lm.cy - p[1]) < lm.sy / 2 + 10)

    out = []
    for cx, cy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        tx, ty = cx * (half - 70), cy * (half - 70)
        near = [p for p in pts if math.hypot(p[0] - tx, p[1] - ty) <= 160]
        if not near:  # no street near this corner: any free point on a 10 m grid around it
            near = [[tx + i * 10.0, ty + j * 10.0] for i in range(-8, 9) for j in range(-8, 9)]
        for p in sorted(near, key=lambda p: math.hypot(p[0] - tx, p[1] - ty)):
            if free(p):
                out.append([round(p[0], 1), round(p[1], 1), 1.0])
                break
    return out


def district_scene(conv: dict[str, Any], seed: int) -> Scene:
    """navsim Scene for a converted district; the take-off corner is chosen by seed."""
    sc = Scene.from_dict(conv["scene"])
    sc.seed = seed
    if conv["starts"]:
        s = conv["starts"][seed % len(conv["starts"])]
        sc.start = (float(s[0]), float(s[1]), float(s[2]))
    return sc
