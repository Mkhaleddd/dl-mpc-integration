import math
import os
import sys

import numpy as np
import torch

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from planning_deep_learning import model
from planning_deep_learning.core import BLUE, YELLOW, Limits, check_prediction, prepare_cones
from planning_deep_learning.path_manager import (
    PathManagerConfig,
    PersistentPathManager,
    compute_pose_confidence,
)


def _arc_lengths(points):
    return [
        math.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(points, points[1:])
    ]


def test_best_model_stateless_and_stateful():
    model_path = os.path.join(
        PKG_ROOT, "planning_deep_learning", "Completed_Models", "best_model.pt"
    )
    net = model.createModel(model_path, device="cpu")
    cones = [
        (3.0, 1.8, BLUE, 0.9),
        (6.0, 1.8, BLUE, 0.9),
        (9.0, 1.8, BLUE, 0.9),
        (3.0, -1.8, YELLOW, 0.9),
        (6.0, -1.8, YELLOW, 0.9),
        (9.0, -1.8, YELLOW, 0.9),
    ]
    rows, observed, reason = prepare_cones(cones, Limits(), colorless=False)
    assert reason == "ok"
    assert len(rows) == 10 and len(rows[0]) == 4

    tensor_in = torch.tensor(rows, dtype=torch.float32)
    with torch.no_grad():
        out_stateless = net.predict(tensor_in, persist_state=False)
    assert tuple(out_stateless.shape) == (15, 2)
    assert net.hidden is None and net.cell is None

    pts, gate_reason, gate_count = check_prediction(out_stateless.numpy(), observed, Limits())
    assert gate_reason == "ok"
    assert gate_count >= 2
    assert len(pts) >= 2

    with torch.no_grad():
        out_s1 = net.predict(tensor_in, persist_state=True)
        assert net.hidden is not None and net.cell is not None
        out_s2 = net.predict(tensor_in, persist_state=True)
    assert tuple(out_s1.shape) == (15, 2)
    assert tuple(out_s2.shape) == (15, 2)
    net.empty_state()
    assert net.hidden is None and net.cell is None


def test_straight_progression_freezes_and_resamples_evenly():
    cfg = PathManagerConfig(sample_spacing_m=0.5, alpha_base=0.3, enable_loop_closure=False)
    mgr = PersistentPathManager(cfg)

    for step in range(25):
        car_x = step * 0.8
        car_y = 0.0
        # Noisy lateral jitter (+/- 0.08m) that should be damped by blending + spline.
        jitter = 0.08 if step % 2 == 0 else -0.08
        pred = [(car_x + k * 1.0, jitter) for k in range(1, 12)]
        res = mgr.update(
            pred,
            car_x,
            car_y,
            0.0,
            stamp_ns=(step + 1) * 100_000_000,
            pose_confidence=0.95,
            lstm_confidence=1.0,
        )
        assert res.valid, res.reason
        assert res.fallback_level == 0
        steps = _arc_lengths(res.points)
        assert all(s >= 0.15 for s in steps), f"Non-increasing or tiny step: {steps}"
        assert abs(res.points[-1][0] - (car_x + 11.0)) < 0.8

    assert len(mgr.frozen_path) > 20
    # Active segment spacing stays tightly around 0.5m
    active_steps = _arc_lengths(mgr.active_path)
    assert all(0.25 <= s <= 0.75 for s in active_steps[:-1]), active_steps


def test_hairpin_does_not_cross_match_return_lane():
    cfg = PathManagerConfig(
        sample_spacing_m=0.5,
        gate_distance_m=0.65,
        enable_loop_closure=False,
    )
    mgr = PersistentPathManager(cfg)

    # Build a U-turn / tight hairpin: outbound along y=0 (x=0..12), arc radius 1.2m,
    # return lane at y=2.4 (close enough in 2D if direction isn't checked!).
    outbound = [(float(k), 0.0) for k in range(1, 13)]
    res = mgr.update(outbound, 0.0, 0.0, 0.0, stamp_ns=1_000_000_000)
    assert res.valid

    # Drive up to x=11, predict around hairpin into return lane y=2.4 heading -X
    turn = [
        (11.0, 0.0),
        (12.2, 0.2),
        (13.0, 1.2),
        (12.2, 2.2),
        (11.0, 2.4),
        (9.5, 2.4),
        (8.0, 2.4),
    ]
    res2 = mgr.update(turn, 10.5, 0.0, 0.0, stamp_ns=2_000_000_000)
    assert res2.valid, res2.reason
    # Now vehicle is on the return lane heading pi (negative X).
    # Prediction points should match the return lane, NOT cross-match outbound y=0!
    ret_pred = [(9.0 - k * 1.0, 2.45) for k in range(8)]
    res3 = mgr.update(ret_pred, 9.5, 2.4, math.pi, stamp_ns=3_000_000_000)
    assert res3.valid, res3.reason
    # Outbound frozen points at y=0 must remain completely untouched.
    assert all(abs(p[1]) < 0.2 for p in mgr.frozen_path[:8])
    # Tail extends towards negative X along y~=2.4
    assert res3.points[-1][0] < 4.0
    assert abs(res3.points[-1][1] - 2.4) < 0.3


def test_validator_rejects_kink_and_recovers_with_hysteresis():
    cfg = PathManagerConfig(
        sample_spacing_m=0.5,
        max_consecutive_failures=4,
        recovery_good_frames=2,
        enable_loop_closure=False,
    )
    mgr = PersistentPathManager(cfg)

    res0 = mgr.update([(float(k), 0.0) for k in range(1, 10)], 0.0, 0.0, 0.0, stamp_ns=100)
    assert res0.valid
    cached = res0.points

    # Bad frame: outside gate / disconnected jump -> Fallback level 1 keeps cached path
    bad = [(float(k), 5.0) for k in range(1, 10)]
    res_bad = mgr.update(bad, 0.5, 0.0, 0.0, stamp_ns=200)
    assert res_bad.valid
    assert res_bad.fallback_level == 1
    assert res_bad.points == cached
    assert mgr.blending_paused

    # First recovery frame: accepted, still recovering hysteresis (1 of 2)
    good1 = [(float(k), 0.1) for k in range(1, 11)]
    res_g1 = mgr.update(good1, 1.0, 0.0, 0.0, stamp_ns=300)
    assert res_g1.valid and res_g1.fallback_level == 0
    assert res_g1.effective_alpha == 0.0  # blending paused during recovery
    assert mgr.blending_paused

    # Second recovery frame: hysteresis completes -> blending re-enabled next frame
    good2 = [(float(k), 0.1) for k in range(2, 12)]
    res_g2 = mgr.update(good2, 1.5, 0.0, 0.0, stamp_ns=400)
    assert res_g2.valid and not mgr.blending_paused

    good3 = [(float(k), 0.1) for k in range(2, 13)]
    res_g3 = mgr.update(good3, 2.0, 0.0, 0.0, stamp_ns=500)
    assert res_g3.valid and res_g3.effective_alpha > 0.0


def test_loop_closure_closes_oval_track():
    cfg = PathManagerConfig(
        sample_spacing_m=0.5,
        enable_loop_closure=True,
        min_loop_distance_m=20.0,
        loop_closure_radius_m=2.5,
    )
    mgr = PersistentPathManager(cfg)

    # Oval / circle of radius 6.0 m (circumference ~ 37.7 m > 20 m)
    radius = 6.0
    total_steps = 48
    for step in range(total_steps):
        theta = 2.0 * math.pi * (step / total_steps)
        car_x = radius * math.cos(theta)
        car_y = radius * math.sin(theta)
        car_yaw = theta + math.pi / 2.0
        pred = [
            (
                radius * math.cos(theta + k * 0.14),
                radius * math.sin(theta + k * 0.14),
            )
            for k in range(1, 10)
        ]
        res = mgr.update(pred, car_x, car_y, car_yaw, stamp_ns=(step + 1) * 100_000_000)
        assert res.valid, res.reason
        if res.loop_closed:
            break

    assert mgr.loop_closed
    assert len(mgr.last_published_path) > 30


def test_pose_confidence_from_covariance():
    zero_cov = [0.0] * 36
    assert compute_pose_confidence(zero_cov) == 1.0
    noisy_cov = [0.0] * 36
    noisy_cov[0] = 0.5
    noisy_cov[7] = 0.5
    conf = compute_pose_confidence(noisy_cov)
    assert 0.1 <= conf < 1.0
