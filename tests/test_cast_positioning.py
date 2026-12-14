"""Synthetic fish tracks and cast sequences. No model, desktop or game capture required."""
from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from maapetit.agent.cast_positioning import CastTrack, partial_arc, same_arc
from maapetit.agent.coastal_vision import CastReticle, FishShadow, aim_and_cast_reticle


def _frame(bank=510):
    frame = np.full((720, 1280, 3), (125, 82, 20), np.uint8)
    frame[:, :bank] = (40, 140, 60)
    return frame


def _fish(x):
    return FishShadow(x, 310, 950, 70, (x - 40, 290, 80, 40), 220, source="ai_fish")


def _scan(track, time, fish, *, frame=None, extra=()):
    return track.observe(
        _frame() if frame is None else frame, time, [fish, *extra], fish.cx, fish.cy, fish.is_gold,
    )


def test_lead_is_bounded_by_evidence_and_resets_on_turn():
    track = CastTrack()
    assert _scan(track, 0, _fish(800)) == (0, 0)
    assert _scan(track, 0.1, _fish(812)) == pytest.approx((6, 0))
    assert _scan(track, 0.2, _fish(824)) == pytest.approx((12, 0))
    assert _scan(track, 0.3, _fish(814)) == (0, 0)
    track.reset()
    assert _scan(track, 0.4, _fish(804)) == (0, 0)
    assert _scan(track, 0.5, _fish(794)) == pytest.approx((-6, 0))


def test_weak_samples_need_two_consistent_displacements():
    track = CastTrack()
    weak = [replace(_fish(x), peak_contrast=30) for x in (800, 812, 824)]
    assert _scan(track, 0, weak[0]) == (0, 0)
    assert _scan(track, 0.1, weak[1]) == (0, 0)
    assert _scan(track, 0.2, weak[2]) == pytest.approx((12, 0))


@pytest.mark.parametrize("fish,dt,bank,extra", [
    (_fish(810), 0.5, 510, ()),                         # stale
    (_fish(810), 0.1, 550, ()),                         # camera motion
    (_fish(810), 0.1, 510, (_fish(850),)),              # crossing
    (_fish(810), 0.1, 510, (_fish(755),)),              # second fish near the old center
    (_fish(810), 0.1, 0, ()),                           # no bank reference
    (_fish(848), 0.1, 510, ()),                         # target jump
    (replace(_fish(810), is_gold=True), 0.1, 510, ()),  # different grade
    (replace(_fish(810), box=(800, 300, 21, 14)), 0.1, 510, ()),
])
def test_ambiguous_motion_uses_the_observed_center(fish, dt, bank, extra):
    track = CastTrack()
    _scan(track, 0, _fish(800))
    assert _scan(track, dt, fish, frame=_frame(bank), extra=extra) == (0, 0)


def test_no_prediction_onto_bank_or_through_a_detection_gap():
    track = CastTrack()
    _scan(track, 0, _fish(533))
    assert _scan(track, 0.1, _fish(523)) == (0, 0)
    _scan(track, 0.2, _fish(800))
    assert track.observe(_frame(), 0.3, [], 800, 310, False) == (0, 0)
    assert _scan(track, 0.4, _fish(810)) == (0, 0)


def _red_frame():
    frame = _frame()
    frame[640:655, 1190:1230] = (20, 190, 245)
    for angle in (-90, -60, -30, 0, 30):
        a = math.radians(angle)
        center = 640 + round(34 * math.cos(a)), 254 + round(23 * math.sin(a))
        cv2.circle(frame, center, 2, (25, 25, 225), -1)
    return frame


def test_arc_needs_hud_consistent_kind_and_position():
    frame = _red_frame()
    assert partial_arc(frame) == ("red", 640, 254)
    frame[635:680, 1175:1255] = 0
    assert partial_arc(frame) is None
    assert partial_arc(frame[:480]) is None
    assert not same_arc(("red", 640, 254), ("miss", 640, 254))
    assert not same_arc(("miss", 830, 350), ("miss", 844, 350))
    assert same_arc(("miss", 830, 350), ("miss", 835, 354))


@pytest.mark.parametrize("side", [-1, 1])
def test_partial_red_ring_off_center_needs_a_center_marker(side):
    frame = _frame()
    frame[640:655, 1190:1230] = (20, 190, 245)
    x, y = 640 + side * 200, 360
    for a in np.arange(-3, 4) * np.pi / 6:
        center = x + side * round(31 * math.cos(a)), y + round(24 * math.sin(a))
        cv2.circle(frame, center, 2, (25, 25, 225), -1)
    assert partial_arc(frame) is None
    cv2.circle(frame, (x, y), 6, (25, 25, 225), -1)
    assert partial_arc(frame) == ("red", x, y)


def test_dashed_white_arc_needs_a_grass_lip_below_it():
    frame = _frame()
    frame[640:655, 1190:1230] = (20, 190, 245)
    for a in np.arange(-5, 6) * np.pi / 16:
        center = round(800 + 66 * math.sin(a)), round(310 - 49.5 * math.cos(a))
        cv2.circle(frame, center, 2, (245, 245, 245), -1)
    assert partial_arc(frame) is None
    frame[318:350, 730:870] = (40, 140, 60)
    arc = partial_arc(frame)
    assert arc is not None and arc[0] == "miss"
    assert math.dist(arc[1:], (800, 310)) <= 2


def _cast(reticles, fish, *, frame, enabled=True, tool_visible=False, stop_on_scan=False):
    clock = [0.0]
    events = []

    def sleep(seconds):
        clock[0] += seconds

    runtime = SimpleNamespace(
        stopped=False, controller=object(), capture_vertical_scale=1.0, capture=lambda: frame,
        sleep=sleep, log=Mock(), find_text=Mock(return_value=None),
    )
    detect = Mock(side_effect=reticles)
    scans = iter(fish)

    def scan(_frame):
        if stop_on_scan:
            runtime.stopped = True
        return next(scans)

    with (
        patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        patch("maapetit.agent.navigation.controller.relative_camera",
              side_effect=lambda _, dx, dy, **kw: events.append((dx, dy))),
        patch("maapetit.agent.fishing_vision.set_left_hold",
              side_effect=lambda _, held, **kw: events.append(held)),
    ):
        result = aim_and_cast_reticle(
            runtime, SimpleNamespace(release=Mock(), check=Mock()),
            SimpleNamespace(detect_cast_reticle=detect),
            SimpleNamespace(is_tool_visible=lambda _: tool_visible),
            initial_target=_fish(800), ocean_side="right", fish_detector=scan,
            verify_fish_before_release=True, predictive_lead=False, motion_recheck=enabled,
        )
    assert events[0] is True and events[-1] is False
    assert result.status == ("stopped" if stop_on_scan else "hit_cast")
    assert detect.call_count == len(reticles)
    return result.drop_xy, events[1:-1]


@pytest.mark.parametrize("enabled,tool_visible", [(True, False), (False, False), (True, True)])
def test_partial_arc_only_steers_once_and_still_requires_native_hit(enabled, tool_visible):
    solid = CastReticle("hit", 800, 310, 0.95, 0.85, 0, 120)
    drop, moves = _cast(
        [None, None, None, solid, solid], [[_fish(800)]] * 2,
        frame=_red_frame(), enabled=enabled, tool_visible=tool_visible,
    )
    assert drop == (800, 310)
    assert len(moves) == int(enabled and not tool_visible)


def test_stop_during_arc_rescan_releases_without_moving():
    _, moves = _cast([None, None], [[_fish(800)]], frame=_red_frame(), stop_on_scan=True)
    assert moves == []


def test_partial_arc_cannot_steer_to_a_missing_target():
    solid = CastReticle("hit", 800, 310, 0.95, 0.85, 0, 120)
    _, moves = _cast([None, None, solid, solid], [[], [_fish(800)]], frame=_red_frame())
    assert moves == []


def test_motion_adjustment_is_rechecked_before_release():
    miss = CastReticle("miss", 690, 310, 0.8, 0.4, 8, 50)
    hit = CastReticle("hit", 790, 310, 0.95, 0.85, 0, 120)
    centered = replace(hit, cx=811)
    drop, moves = _cast(
        [miss, hit, hit, centered, centered], [[_fish(800)], [_fish(810)], [_fish(811)]], frame=_frame(),
    )
    assert len(moves) == 2 and all(dx > 0 and dy == 0 for dx, dy in moves)
    assert drop == (811, 310)
    # The default strategy leaves the same sub-threshold 20 px offset alone.
    drop, moves = _cast([miss, hit, hit], [[_fish(800)], [_fish(810)]], frame=_frame(), enabled=False)
    assert len(moves) == 1 and drop == (790, 310)
