"""Protocol v3: per-round randomisation, no-fly zones, wind, scoring, wire format, dry HTTP path.

Pure Python, no network (except localhost), no torch: the encoder grounding is replaced by an
oracle stub where a miner is needed.

    python -m pytest -q tests/
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import threading
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import _path  # noqa: E402,F401

from planner import augment, geom, journal, wire  # noqa: E402
from planner.astar import plan  # noqa: E402
from planner.rounds import Round, make_round, score_answer  # noqa: E402
from planner.sim import fly, score_components  # noqa: E402
from planner.tasks import goal_for  # noqa: E402
from planner.world import Landmark, Scene, generate_scene  # noqa: E402


def box(id_: str, kind: str, cx: float, cy: float, s: float, h: float, color: str | None = None) -> Landmark:
    poly = [[cx - s, cy - s], [cx + s, cy - s], [cx + s, cy + s], [cx - s, cy + s]]
    return Landmark(id=id_, kind=kind, color=color, cx=cx, cy=cy, sx=2 * s, sy=2 * s, height=h, obstacle=h > 0,
                    poly=poly, anchor=[cx, cy])


def district_pool() -> dict:
    """A synthetic 'OSM' district (polygons) on a 600 m square: a grid of typed buildings + parks."""
    rng = random.Random(5)
    kinds = ["hotel", "hospital", "school", "museum", "office building", "church", "library", "building", "building"]
    lms, k = [], 0
    for i in range(-5, 6):
        for j in range(-5, 6):
            k += 1
            if (i + j) % 7 == 0:
                lms.append(Landmark(id=f"L{k:03d}", kind=rng.choice(["park", "plaza"]), color=None, cx=i * 50.0, cy=j * 50.0,
                                    sx=30, sy=30, height=0.0, obstacle=False,
                                    poly=[[i * 50 - 15, j * 50 - 15], [i * 50 + 15, j * 50 - 15], [i * 50 + 15, j * 50 + 15], [i * 50 - 15, j * 50 + 15]],
                                    anchor=[i * 50.0, j * 50.0]))
            else:
                lms.append(box(f"B{k:03d}", rng.choice(kinds), i * 50.0 + rng.uniform(-5, 5), j * 50.0 + rng.uniform(-5, 5),
                               rng.uniform(8, 15), round(rng.uniform(8, 70), 1), rng.choice([None, None, "red", "white"])))
    sc = Scene(seed=0, landmarks=lms, area_half=300.0, source="osm:test", attribution="test")
    return {"synthetic": {"district": "synthetic", "title": "Synthetic", "city": "Nowhere", "center": [0, 0],
                          "half": 300.0, "scene": sc.to_dict()}}


POOL = district_pool()


def oracle_answer(r: Round, no_fly: bool = True) -> dict:
    tgt = r.scene.by_id(r.target_id)
    goal = goal_for(tgt, r.goal_type, {k: v for k, v in r.params.items() if k != "desc"})
    return {"target_id": r.target_id, "goal_type": r.goal_type,
            "waypoints": plan(r.scene, goal, tgt, no_fly=r.no_fly if no_fly else [])}


class TransformTests(unittest.TestCase):
    def test_transform_keeps_geometry_and_window(self):
        base = Scene.from_dict(POOL["synthetic"]["scene"])
        rng = random.Random(1)
        for _ in range(10):
            xf = augment.random_transform(base.area_half, rng)
            sc = augment.transform_scene(base, xf, rng)
            h = xf["half"]
            self.assertEqual(sc.area_half, h)
            self.assertGreater(len(sc.landmarks), 20)
            ids = [lm.id for lm in sc.landmarks]
            self.assertEqual(len(ids), len(set(ids)))
            for lm in sc.landmarks:
                x0, x1, y0, y1 = geom.bbox(lm.poly)
                self.assertTrue(x0 >= -h - 1e-6 and x1 <= h + 1e-6 and y0 >= -h - 1e-6 and y1 <= h + 1e-6)
                self.assertGreater(geom.area(lm.poly), 0)  # CCW after mirroring
                if lm.edge:
                    self.assertEqual(lm.kind, "building")
                    self.assertIsNone(lm.color)
                    self.assertTrue(lm.obstacle)
            # an uncut building keeps its area and height (rigid transform)
            whole = [lm for lm in sc.landmarks if lm.obstacle and not lm.edge]
            self.assertTrue(any(abs(geom.area(lm.poly) - 4 * (lm.sx / 2) ** 2) < 400 for lm in whole))

    def test_xf_point_is_rigid(self):
        xf = {"half": 180, "theta": 0.7, "mirror": True, "offset": [10, -5]}
        a, b = augment.xf_point(xf, 0, 0), augment.xf_point(xf, 30, 40)
        self.assertAlmostEqual(math.dist(a, b), 50.0, places=6)

    def test_ids_are_shuffled(self):
        base = Scene.from_dict(POOL["synthetic"]["scene"])
        xf = {"half": 180, "theta": 0.0, "mirror": False, "offset": [0, 0]}
        a = augment.transform_scene(base, xf, random.Random(1))
        b = augment.transform_scene(base, xf, random.Random(2))
        pos_a = {(round(lm.cx), round(lm.cy)): lm.id for lm in a.landmarks}
        pos_b = {(round(lm.cx), round(lm.cy)): lm.id for lm in b.landmarks}
        same = sum(1 for k in pos_a if pos_b.get(k) == pos_a[k])
        self.assertLess(same, len(pos_a) // 3)


class NoFlyAndWindTests(unittest.TestCase):
    def test_zones_avoid_start_and_goal(self):
        rng = random.Random(3)
        for _ in range(30):
            zones = augment.make_no_fly((-150, -150, 1), (120, 140, 30), 180, rng, 3)
            for z in zones:
                self.assertGreaterEqual(augment.nfz_dist(z, -150, -150), 15)
                self.assertGreaterEqual(augment.nfz_dist(z, 120, 140), 15)
                self.assertIn(z["shape"], ("circle", "polygon"))

    def test_sim_counts_intrusion_and_planner_avoids_it(self):
        sc = Scene(seed=0, landmarks=[], start=(-100.0, 0.0, 1.0), area_half=150.0)
        zone = {"id": "NFZ1", "shape": "circle", "center": [0.0, 0.0], "radius": 30.0}
        goal = (100.0, 0.0, 20.0)
        straight = [(-100.0, 0.0, 20.0), (100.0, 0.0, 20.0)]
        r1 = fly(sc, straight, goal, 3.0, no_fly=[zone])
        self.assertGreater(r1.nofly_s, 1.0)
        self.assertEqual(r1.nofly_zones, ["NFZ1"])
        wps = plan(sc, goal, None, no_fly=[zone])
        r2 = fly(sc, [tuple(w) for w in wps], goal, 3.0, no_fly=[zone])
        self.assertEqual(r2.nofly_s, 0.0)
        self.assertTrue(r2.reached)
        s1 = score_components(r1, sc, goal, 3.0)["score"]
        s2 = score_components(r2, sc, goal, 3.0)["score"]
        self.assertLess(s1, 0.11)
        self.assertGreater(s2, 0.6)

    def test_headwind_is_slower_than_tailwind(self):
        sc = Scene(seed=0, landmarks=[], start=(-120.0, 0.0, 1.0), area_half=150.0)
        goal = (120.0, 0.0, 40.0)
        wps = [(-120.0, 0.0, 40.0), (120.0, 0.0, 40.0)]
        head = {"vector_10m": [-6.0, 0.0], "z0_m": 0.5, "max_factor": 1.4, "gust_sigma": 0.0}
        tail = {"vector_10m": [6.0, 0.0], "z0_m": 0.5, "max_factor": 1.4, "gust_sigma": 0.0}
        th = fly(sc, wps, goal, 3.0, wind=head).time_s
        tt = fly(sc, wps, goal, 3.0, wind=tail).time_s
        self.assertGreater(th, tt * 1.3)
        self.assertGreater(abs(augment.wind_at(head, 60)[0]), abs(augment.wind_at(head, 5)[0]))  # stronger aloft

    def test_clearance_term(self):
        b = box("B001", "hotel", 0, 0, 10, 40)
        sc = Scene(seed=0, landmarks=[b], start=(-60.0, 12.0, 1.0), area_half=100.0)
        goal = (60.0, 12.0, 10.0)
        near = fly(sc, [(-60.0, 12.0, 10.0), (60.0, 12.0, 10.0)], goal, 3.0)  # 2 m past the wall
        far = fly(sc, [(-60.0, 12.0, 10.0), (-60.0, 30.0, 10.0), (60.0, 30.0, 10.0), (60.0, 12.0, 10.0)], goal, 3.0)
        self.assertIsNone(near.collision)
        self.assertLess(near.min_clearance, 3.0)
        self.assertGreater(far.min_clearance, near.min_clearance)


class RoundTests(unittest.TestCase):
    def test_rounds_are_solvable_and_deterministic(self):
        for seed in range(1, 13):
            r = make_round(seed, POOL)
            r2 = make_round(seed, POOL)
            self.assertEqual(r.instruction, r2.instruction)
            self.assertEqual(r.target_id, r2.target_id)
            self.assertTrue(r.reference["flight"]["reached"])
            self.assertEqual(r.reference["flight"]["nofly_s"], 0.0)
            pub = r.public()
            self.assertNotIn("target_id", json.dumps(pub))
            self.assertNotIn("synthetic", json.dumps(pub))  # district name is not sent to miners
            tgt = r.scene.by_id(r.target_id)
            self.assertFalse(tgt.edge)

    def test_oracle_beats_nofly_ignorer_and_garbage(self):
        good, bad, junk = [], [], []
        for seed in range(20, 40):
            r = make_round(seed, POOL)
            good.append(score_answer(r, oracle_answer(r), 0)["score"])
            bad.append(score_answer(r, oracle_answer(r, no_fly=False), 1)["score"])
            junk.append(score_answer(r, {"waypoints": [[0, 0, 300]]}, 2)["score"])
        self.assertGreater(sum(good) / len(good), 0.85)
        self.assertLess(sum(bad) / len(bad), sum(good) / len(good) - 0.2)
        self.assertLess(max(junk), 0.2)

    def test_malformed_answers_score_zero(self):
        r = make_round(7, POOL)
        for ans in (None, {}, {"waypoints": "x"}, {"waypoints": [[1, 2]]}, {"waypoints": [[1, 2, float("nan")]]},
                    {"waypoints": [[0, 0, 10]] * 400}):
            out = score_answer(r, ans, 0)
            self.assertEqual(out["score"], 0.0)
            self.assertIn("error", out)

    def test_procedural_rounds(self):
        r = make_round(11, None)
        self.assertIsNone(r.district)
        self.assertGreater(score_answer(r, oracle_answer(r), 0)["score"], 0.6)


class WireAndJournalTests(unittest.TestCase):
    def test_wire_roundtrip(self):
        r = make_round(3, POOL)
        f = wire.request_fields(r.public())
        p = wire.payload_from_fields(json.loads(json.dumps(f)))
        self.assertEqual(p["instruction"], r.instruction)
        self.assertEqual(len(p["scene"]["landmarks"]), len(r.scene.landmarks))
        self.assertEqual(p["constraints"]["no_fly"], r.no_fly)
        a = wire.answer_from_fields(wire.answer_fields({"target_id": "B001", "waypoints": [[1, 2, 3]], "error": "x"}))
        self.assertEqual(a["error"], "x")

    def test_task_sentence_drops_constraints(self):
        from planner.grounding import task_sentence

        s = task_sentence("Mission: Land on the roof of the red hotel. Stay out of the no-fly zones. Mind the wind.")
        self.assertEqual(s, "Land on the roof of the red hotel.")
        self.assertEqual(task_sentence("Hover 5 m above the park."), "Hover 5 m above the park.")

    def test_journal_round(self):
        import tempfile

        r = make_round(5, POOL)
        with tempfile.TemporaryDirectory() as d:
            os.environ["PLANNER_STATUS_DIR"] = d
            try:
                res = score_answer(r, oracle_answer(r), 0)
                det = journal.round_detail(r, [{"uid": 0, "hotkey": "x", "result": res}], "dry", None, None,
                                           {"synthetic": {"title": "Synthetic"}})
                journal.write_round(det)
                with open(os.path.join(d, "rounds.jsonl"), encoding="utf-8") as f:
                    row = json.loads(f.readline())
                self.assertEqual(row["round_id"], r.round_id)
                self.assertEqual(row["district"], "synthetic")
                with open(os.path.join(d, "rounds", f"{r.round_id}.json"), encoding="utf-8") as f:
                    full = json.load(f)
                self.assertEqual(full["truth"]["target_id"], r.target_id)
                self.assertTrue(full["miners"][0]["result"]["track"])
            finally:
                os.environ.pop("PLANNER_STATUS_DIR", None)


class DryHttpTests(unittest.TestCase):
    def test_dry_round_over_http_with_oracle_miner(self):
        """A dry miner whose grounding is the validator's truth (stubbed) answers over HTTP."""
        import socket
        import tempfile

        from planner import dry, rounds

        truth: dict = {}
        stub = types.ModuleType("planner.grounding")

        class G:  # noqa: D401
            pass

        def ground(instruction, scene):
            g = G()
            g.target = scene.by_id(truth["target_id"])
            g.goal_type, g.params = truth["goal_type"], truth["params"]
            g.confidence, g.parse = 1.0, {"oracle": True}
            return g

        stub.ground = ground
        real = sys.modules.get("planner.grounding")
        sys.modules["planner.grounding"] = stub
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        threading.Thread(target=dry.serve_miner, args=(port, "astar", "127.0.0.1"), daemon=True).start()
        orig = rounds.make_round

        def mk(seed, pool=None, **kw):
            r = orig(seed, POOL, **kw)
            truth.update(target_id=r.target_id, goal_type=r.goal_type,
                         params={k: v for k, v in r.params.items() if k != "desc"})
            return r

        dry.make_round = mk
        try:
            with tempfile.TemporaryDirectory() as d:
                os.environ["PLANNER_STATUS_DIR"] = d
                import time

                time.sleep(0.3)
                dry.run_dry_validator([("oracle", f"http://127.0.0.1:{port}")], interval=0, timeout=30,
                                      pool_dir=None, rounds=2)
                with open(os.path.join(d, "validator.json"), encoding="utf-8") as f:
                    snap = json.load(f)
                self.assertEqual(snap["mode"], "dry")
                self.assertEqual(snap["rounds_total"], 2)
                self.assertGreater(snap["leaderboard"][0]["ema"], 0.3)
        finally:
            dry.make_round = orig
            os.environ.pop("PLANNER_STATUS_DIR", None)
            if real is not None:
                sys.modules["planner.grounding"] = real
            else:
                sys.modules.pop("planner.grounding", None)


if __name__ == "__main__":
    unittest.main()
