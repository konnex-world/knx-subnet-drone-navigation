"""Mission-mode plans (konnex/051): orbit / look_at / photo / report parsing, geometry, hard safety. Pure Python."""
import math
import sys
import types

import pytest

try:  # the CPU test runner may not have bittensor installed: plan.py only needs the package import to succeed
    import bittensor  # noqa: F401
except ImportError:
    bt = types.ModuleType("bittensor")
    bt.Synapse = type("Synapse", (), {})
    sys.modules["bittensor"] = bt

from template.organic.plan import hard_safety, parse_plan, waypoints  # noqa: E402

POSE = {"x": 0.0, "y": 0.0, "z": 60.0, "yaw": 0.0}


def test_orbit_arc_keeps_radius_and_faces_centre():
    p = parse_plan({"motion_kind": "orbit", "center_forward_m": 60, "center_right_m": 0, "angle_deg": 90})
    wps = waypoints(p, POSE)
    assert len(wps) == 6
    for w in wps:
        assert math.isclose(math.hypot(w["x"] - 60, w["y"]), 60, abs_tol=1e-6)
        assert math.isclose(math.atan2(0 - w["y"], 60 - w["x"]), w["yaw"], abs_tol=1e-6)
    assert wps[-1]["y"] < 0  # + angle: the drone slides to its right (y < 0 for yaw 0)


def test_orbit_negative_angle_goes_left_and_climbs():
    p = parse_plan({"motion_kind": "orbit", "center_forward_m": 40, "center_right_m": 10, "angle_deg": -60, "up_m": 12})
    wps = waypoints(p, POSE)
    assert wps[-1]["y"] > 0 and math.isclose(wps[-1]["z"], 72, abs_tol=1e-6)


def test_orbit_radius_and_angle_clamped():
    p = parse_plan({"motion_kind": "orbit", "center_forward_m": 3, "center_right_m": 0, "angle_deg": 400})
    assert any("radius" in n for n in p.notes) and p.angle_deg == 180
    with pytest.raises(ValueError):
        parse_plan({"motion_kind": "orbit", "center_forward_m": 30, "angle_deg": 1})


def test_orbit_hard_safety_ground_and_area():
    p = parse_plan({"motion_kind": "orbit", "center_forward_m": 60, "center_right_m": 0, "angle_deg": 90, "up_m": -30})
    assert hard_safety(p, {**POSE, "z": 20}, None)
    p = parse_plan({"motion_kind": "orbit", "center_forward_m": 200, "angle_deg": 180})
    assert hard_safety(p, {**POSE, "x": 800}, None)


def test_look_at_turns_towards_target():
    p = parse_plan({"motion_kind": "look_at", "target_forward_m": 10, "target_right_m": 10})
    assert math.isclose(waypoints(p, POSE)[0]["yaw"], -math.pi / 4)
    with pytest.raises(ValueError):
        parse_plan({"motion_kind": "look_at", "target_forward_m": 50, "target_right_m": 0})


def test_photo_report_terminal_flags():
    assert parse_plan({"motion_kind": "photo", "caption": "north facade"}).caption == "north facade"
    assert not parse_plan({"motion_kind": "photo", "caption": "x"}).terminal
    assert parse_plan({"motion_kind": "report", "report_text": "done"}).terminal
    for bad in ({"motion_kind": "photo"}, {"motion_kind": "report"}):
        with pytest.raises(ValueError):
            parse_plan(bad)


def test_roundtrip_through_to_dict():
    for raw in ({"motion_kind": "orbit", "center_forward_m": 50, "center_right_m": -5, "angle_deg": 90, "up_m": 4},
                {"motion_kind": "look_at", "target_forward_m": 20, "target_right_m": 20},
                {"motion_kind": "photo", "caption": "east side"}, {"motion_kind": "report", "report_text": "ok"}):
        p = parse_plan(raw)
        q = parse_plan(p.to_dict())
        assert q.kind == p.kind and q.summary() == p.summary()


def test_orbit_pitch_looks_down_at_a_centre_below():
    p = parse_plan({"motion_kind": "orbit", "center_forward_m": 60, "center_right_m": 0, "center_up_m": -60, "angle_deg": 90})
    wps = waypoints(p, POSE)
    assert all(math.isclose(w["pitch"], -45, abs_tol=1.0) for w in wps)
    q = parse_plan({"motion_kind": "look_at", "target_forward_m": 0.0, "target_right_m": 30, "target_up_m": 30})
    assert math.isclose(waypoints(q, POSE)[0]["pitch"], 30, abs_tol=1.0)  # clamped


def test_pixel_target_resolves_with_camera_tilt():
    from template.organic.plan import resolve_px

    p = parse_plan({"motion_kind": "orbit", "target_u": 0.5, "target_v": 0.5, "target_dist_m": 100, "angle_deg": 90})
    resolve_px(p, {"pitch": 0.0})
    assert math.isclose(p.center_forward_m, 100, abs_tol=0.1) and abs(p.center_right_m) < 0.1 and abs(p.center_up_m) < 0.1
    p = parse_plan({"motion_kind": "look_at", "target_u": 0.5, "target_v": 0.5, "target_dist_m": 100})
    resolve_px(p, {"pitch": -45.0})
    assert math.isclose(p.center_up_m, -70.7, abs_tol=0.5) and math.isclose(p.center_forward_m, 70.7, abs_tol=0.5)
    p = parse_plan({"motion_kind": "orbit", "target_u": 1.0, "target_v": 0.5, "target_dist_m": 100, "angle_deg": 90})
    resolve_px(p, {"pitch": 0.0})
    assert p.center_right_m > 60  # right edge of a 90 degree view = 45 degrees to the right
    with pytest.raises(ValueError):
        parse_plan({"motion_kind": "orbit", "target_u": 0.5, "target_v": 0.5, "angle_deg": 90})


def test_pixel_plan_survives_the_miner_roundtrip():
    from template.organic.plan import resolve_px

    p = parse_plan({"motion_kind": "orbit", "target_u": 0.4, "target_v": 0.3, "target_dist_m": 120, "angle_deg": -90})
    q = parse_plan(p.to_dict())
    assert q.px == p.px and q.angle_deg == -90
    resolve_px(q, {"pitch": -10})
    assert "r=" in q.summary() and q.to_dict()["center_forward_m"] > 0


def test_shoot_and_return_start_parse():
    from template.organic.plan import parse_plan, resolve_px
    p = parse_plan({"motion_kind": "shoot", "side": "East", "target_u": 0.5, "target_v": 0.5, "target_dist_m": 100,
                    "caption": "east side of the dome building"})
    assert p.kind == "shoot" and p.side == "east"
    p = resolve_px(p, {"x": 0, "y": 0, "z": 80, "yaw": 0, "pitch": -6})
    d = p.to_dict()
    assert d["motion_kind"] == "shoot" and d["center_forward_m"] > 90 and d["caption"]
    assert parse_plan({"motion_kind": "return_start"}).kind == "return_start"
    for bad in ({"motion_kind": "shoot", "side": "up", "caption": "x", "center_forward_m": 50},
                {"motion_kind": "shoot", "side": "north", "center_forward_m": 50}):
        try:
            parse_plan(bad)
            raise AssertionError("must fail")
        except ValueError:
            pass
