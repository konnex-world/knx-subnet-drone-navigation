"""OSM -> navsim converter and polygon support. Pure Python, no network, no torch:

    python -m unittest tests.test_navsim_osm -v      (or pytest tests/test_navsim_osm.py)
"""

from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import _navsim_path  # noqa: E402,F401

from template.navsim import geom, osm  # noqa: E402
from template.navsim.planner import plan  # noqa: E402
from template.navsim.sim import fly, score_flight  # noqa: E402
from template.navsim.tasks import goal_for, make_task, make_task_in_scene, matches, render_description  # noqa: E402
from template.navsim.world import Landmark, Scene, kind_matches, relation_holds  # noqa: E402

DIST = "manhattan-midtown"
LAT0, LON0 = osm.DISTRICTS[DIST]["lat"], osm.DISTRICTS[DIST]["lon"]
MLAT, MLON = osm._m_per_deg(LAT0)


def ll(x: float, y: float) -> dict:
    """metres (east, north) from the district centre -> {"lat", "lon"}"""
    return {"lat": LAT0 + y / MLAT, "lon": LON0 + x / MLON}


def way(i: int, pts: list[tuple[float, float]], tags: dict, closed: bool = True) -> dict:
    nodes = list(range(i * 100, i * 100 + len(pts)))
    g = [ll(*p) for p in pts]
    if closed:
        nodes.append(nodes[0])
        g.append(g[0])
    return {"type": "way", "id": i, "nodes": nodes, "geometry": g, "tags": tags}


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def fixture() -> dict:
    els = [
        way(1, rect(-100, -100, -60, -60), {"building": "yes", "height": "120 m"}),  # high-rise, untyped
        way(2, rect(0, 0, 30, 20), {"building": "yes", "building:levels": "5"}),  # hotel via the POI below
        {"type": "node", "id": 9001, **ll(15, 10), "tags": {"tourism": "hotel", "name": "Test Hotel"}},
        way(3, rect(60, 0, 80, 40), {"building": "church", "amenity": "place_of_worship", "building:colour": "#b03a2e"}),
        way(4, rect(-40, 80, -20, 100), {"building": "apartments", "building:colour": "pink"}),  # ambiguous hue
        way(5, rect(100, 100, 110, 104), {"building": "shed"}),  # estimated 3.5 m
        # L-shaped office building (anchor must be inside the L)
        way(6, [(-200, 0), (-140, 0), (-140, 20), (-180, 20), (-180, 60), (-200, 60)], {"building": "office"}),
        # multipolygon courtyard building split into two outer ways + one inner
        {"type": "relation", "id": 77, "tags": {"type": "multipolygon", "building": "school"}, "members": [
            {"type": "way", "role": "outer", "geometry": [ll(150, -150), ll(200, -150), ll(200, -100)]},
            {"type": "way", "role": "outer", "geometry": [ll(200, -100), ll(150, -100), ll(150, -150)]},
            {"type": "way", "role": "inner", "geometry": [ll(165, -135), ll(185, -135), ll(185, -115), ll(165, -115), ll(165, -135)]},
        ]},
        way(8, rect(-120, -260, -20, -180), {"leisure": "park", "name": "Test Park"}),
        way(9, rect(100, -260, 160, -220), {"leisure": "pitch", "sport": "soccer"}),
        way(10, rect(-280, 120, -240, 160), {"amenity": "parking"}),
        way(11, [(-300, -40), (300, -40)], {"highway": "secondary"}, closed=False),
        way(12, [(-240, -300), (-240, 300)], {"highway": "residential"}, closed=False),
        way(13, [(240, -300), (240, 300)], {"highway": "residential"}, closed=False),
        way(14, rect(292, 292, 400, 400), {"building": "yes", "height": "30"}),  # mostly outside: dropped
        way(15, rect(-10, 200, 10, 210), {"building": "roof"}),  # canopy: skipped
    ]
    return {"elements": els, "_konnex": {"fetched": "test"}}


class TestParsing(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual(osm.parse_length("12"), 12.0)
        self.assertEqual(osm.parse_length("12.5 m"), 12.5)
        self.assertEqual(osm.parse_length("12,5"), 12.5)
        self.assertAlmostEqual(osm.parse_length("100'"), 30.48, places=2)
        self.assertEqual(osm.parse_length("10;14"), 14.0)
        self.assertIsNone(osm.parse_length("tall"))
        self.assertIsNone(osm.parse_length(None))

    def test_colours(self):
        self.assertEqual(osm.colour_word(osm.parse_rgb("#ffffff")), "white")
        self.assertEqual(osm.colour_word(osm.parse_rgb("grey")), "gray")
        self.assertEqual(osm.colour_word(osm.parse_rgb("#b03a2e")), "red")
        self.assertIsNone(osm.colour_word(osm.parse_rgb("pink")))  # no navsim word close enough: stay unnamed
        self.assertIsNone(osm.colour_word(osm.parse_rgb("nonsense")))


class TestConvert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conv = osm.convert(fixture(), DIST)
        cls.scene = Scene.from_dict(cls.conv["scene"])
        cls.by_osm = {lm.osm: lm for lm in cls.scene.landmarks}

    def test_buildings_and_skips(self):
        b = [lm for lm in self.scene.landmarks if lm.obstacle]
        self.assertEqual({lm.osm for lm in b},
                         {"way/1", "way/2", "way/3", "way/4", "way/5", "way/6", "relation/77"})
        self.assertNotIn("way/14", self.by_osm)  # outside the square
        self.assertNotIn("way/15", self.by_osm)  # building=roof

    def test_heights(self):
        self.assertEqual(self.by_osm["way/1"].height, 120.0)
        self.assertAlmostEqual(self.by_osm["way/2"].height, 16.0, places=1)  # 5 levels x 3.2
        self.assertEqual(self.by_osm["way/5"].height, 3.5)
        src = self.conv["stats"]["height_src"]
        self.assertEqual(src.get("height"), 1)
        self.assertGreaterEqual(src.get("estimate", 0), 3)

    def test_kinds(self):
        k = {o: lm.kind for o, lm in self.by_osm.items()}
        self.assertEqual(k["way/1"], "building")  # untyped stays generic (high-rise is a derived class)
        self.assertTrue(kind_matches(self.by_osm["way/1"], "high-rise"))
        self.assertEqual(k["way/2"], "hotel")  # from the POI node inside
        self.assertEqual(self.by_osm["way/2"].name, None)  # POI name is not the building's name
        self.assertEqual(k["way/3"], "church")
        self.assertTrue(kind_matches(self.by_osm["way/3"], "place of worship"))
        self.assertEqual(k["way/4"], "apartment block")
        self.assertEqual(k["way/6"], "office building")
        self.assertEqual(k["relation/77"], "school")
        self.assertEqual(k["way/8"], "park")
        self.assertEqual(k["way/9"], "soccer field")
        self.assertEqual(k["way/10"], "parking lot")

    def test_colour_only_when_tagged(self):
        self.assertEqual(self.by_osm["way/3"].color, "red")
        self.assertIsNone(self.by_osm["way/4"].color)  # pink: tagged but not one of our words
        self.assertIsNone(self.by_osm["way/1"].color)
        self.assertEqual(self.conv["stats"]["colour"], 2)

    def test_geometry(self):
        lm = self.by_osm["way/1"]
        x0, x1, y0, y1 = geom.bbox(lm.poly)
        self.assertAlmostEqual(x0, -100, delta=0.05)
        self.assertAlmostEqual(y1, -60, delta=0.05)
        self.assertAlmostEqual(lm.cx, -80, delta=0.05)
        self.assertAlmostEqual(lm.sx, 40, delta=0.1)
        self.assertGreater(geom.area(lm.poly), 0)  # counter-clockwise
        el = self.by_osm["way/6"]  # L-shape: anchor inside the polygon, not in the notch
        self.assertTrue(geom.point_in_poly(el.ax, el.ay, el.poly))
        self.assertFalse(geom.point_in_poly(el.cx + 15, el.cy + 15, el.poly))
        school = self.by_osm["relation/77"]
        self.assertAlmostEqual(abs(geom.area(school.poly)), 2500, delta=5)  # assembled from two ways
        holes = self.conv["layers"]["buildings"][school.id]["holes"]
        self.assertEqual(len(holes), 1)

    def test_layers_and_starts(self):
        L = self.conv["layers"]
        self.assertEqual(len([r for r in L["roads"] if r["cls"] == "secondary"]), 1)
        self.assertTrue(any(a["type"] == "green" for a in L["areas"]))
        self.assertGreaterEqual(len(self.conv["starts"]), 2)
        for s in self.conv["starts"]:
            self.assertTrue(all(lm.dist_xy(s[0], s[1]) >= 8.0 for lm in self.scene.buildings))

    def test_roundtrip_json(self):
        d = json.loads(json.dumps(self.conv["scene"]))
        sc = Scene.from_dict(d)
        self.assertEqual(sc.to_dict(), d)
        self.assertEqual(sc.area_half, 300.0)
        self.assertTrue(sc.attribution.startswith("© OpenStreetMap"))


class TestPolygonPhysics(unittest.TestCase):
    def setUp(self):
        L = [[0, 0], [40, 0], [40, 10], [10, 10], [10, 40], [0, 40]]
        self.L = Landmark("B1", "office building", None, 20, 20, 40, 40, 30.0, True, poly=L,
                          anchor=list(geom.interior_point(L)))
        self.scene = Scene(seed=1, landmarks=[self.L], start=(-60.0, -60.0, 1.0), area_half=100.0, source="osm:test")

    def test_contains_and_distance(self):
        self.assertTrue(self.L.contains_xy(5, 30))
        self.assertFalse(self.L.contains_xy(30, 30))  # the notch of the L is free space
        self.assertAlmostEqual(self.L.dist_xy(30, 30), 20.0, places=6)

    def test_drone_flies_through_the_notch(self):
        # waypoints at 10 m altitude into the notch of the L: no collision with a polygon model
        wps = [(-60, -60, 10), (-60, 60, 10), (25, 60, 10), (25, 25, 10)]
        res = fly(self.scene, wps, (25, 25, 10), 3.0, seed=1)
        self.assertIsNone(res.collision)
        self.assertTrue(res.reached)
        # straight into the arm: crash
        res2 = fly(self.scene, [(-60, -60, 10), (5, 30, 10)], (5, 30, 10), 3.0, seed=1)
        self.assertEqual(res2.collision, "building")

    def test_goals_use_anchor_and_extent(self):
        g = goal_for(self.L, "roof", {})
        self.assertTrue(geom.point_in_poly(g[0], g[1], self.L.poly))
        s = goal_for(self.L, "side", {"dir": "east", "a": 8})
        # from the anchor (in the vertical arm) the ray east leaves the footprint at the arm's east wall
        self.assertFalse(geom.point_in_poly(s[0], s[1], self.L.poly))
        self.assertAlmostEqual(s[0], self.L.ax + geom.ray_exit(self.L.poly, self.L.ax, self.L.ay, 1, 0) + 6.0, places=6)
        self.assertGreater(self.L.dist_xy(s[0], s[1]), 3.0)  # task generator still demands 4.5 m clearance
        self.assertAlmostEqual(s[1], self.L.ay, places=6)
        self.assertEqual(s[2], 8.0)
        box = Landmark("B2", "hotel", None, 0, 0, 20, 10, 20.0, True)
        self.assertEqual(goal_for(box, "side", {"dir": "east", "a": 5}), (16.0, 0.0, 5.0))  # v2 formula kept

    def test_planner_reaches_roof(self):
        g = goal_for(self.L, "roof", {})
        wps = plan(self.scene, g, self.L)
        res = fly(self.scene, [tuple(w) for w in wps], g, 3.0, seed=2)
        self.assertTrue(res.reached, res.to_dict())

    def test_relations_between_footprints(self):
        park = Landmark("L1", "park", None, 20, -60, 200, 60, 0.0, False,
                        poly=[[-80, -90], [120, -90], [120, -30], [-80, -30]], anchor=[20, -60])
        # big park: the L is 30 m north of the park edge although 60+ m from its centre
        self.assertTrue(relation_holds(self.L, park, "north"))
        self.assertFalse(relation_holds(self.L, park, "south"))
        self.assertFalse(relation_holds(self.L, park, "next to"))
        near = Landmark("L2", "plaza", None, 20, -15, 40, 10, 0.0, False,
                        poly=[[0, -20], [40, -20], [40, -10], [0, -10]], anchor=[20, -15])
        self.assertTrue(relation_holds(self.L, near, "next to"))


class TestTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conv = osm.convert(fixture(), DIST)

    def test_tasks_are_truthful_and_reachable(self):
        for seed in range(12):
            sc = osm.district_scene(self.conv, seed)
            t = make_task_in_scene(sc, seed)
            desc = t.params["desc"]
            m = matches(sc, desc)
            self.assertEqual([x.id for x in m], [t.target_id], t.instruction)
            tgt = sc.by_id(t.target_id)
            if desc.get("color"):
                self.assertEqual(desc["color"], tgt.color)
            wps = plan(sc, t.goal, tgt)
            res = fly(sc, [tuple(w) for w in wps], t.goal, t.radius, seed=seed)
            self.assertTrue(res.reached, (t.instruction, res.to_dict()))
            self.assertGreater(score_flight(res, sc, t.goal, t.radius), 0.75)

    def test_never_names_an_untagged_colour(self):
        import random

        sc = osm.district_scene(self.conv, 0)
        for lm in sc.landmarks:
            if lm.color is None:
                for _ in range(5):
                    s = render_description({"kind": lm.kind}, random.Random(1))
                    self.assertNotIn("red", s)

    def test_procedural_unchanged(self):
        # v2 scenes serialize without the new optional keys
        t = make_task(5)
        d = t.scene.to_dict()
        self.assertNotIn("source", d)
        for lm in d["landmarks"]:
            self.assertFalse({"poly", "anchor", "name", "osm"} & set(lm))
        self.assertEqual(d["area_half"], 120.0)


if __name__ == "__main__":
    unittest.main()
