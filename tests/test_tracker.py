"""Small deterministic counterexamples. No external labels or downloads needed."""

from dataclasses import replace
import json
from math import pi

import numpy as np
import pytest

from gaptrack.geometry import wrap
from gaptrack.kalman import ConstantVelocity, F, Q, R
from gaptrack.tracker import Tracker
from gaptrack.types import Box, Detection


def box(x=0.0, z=20.0, yaw=0.0, length=4.0):
    return Box(x, 1.6, z, yaw, length, 1.8, 1.5)


def det(frame, x=0.0, row=1, **kwargs):
    return Detection(frame, row, box(x, **kwargs), 4.0)


def established(method, xs=(0.0,), **cfg):
    tracker = Tracker(method, cfg)
    for f in (0, 1):
        tracker.step(f, [det(f, x, idx+1) for idx, x in enumerate(xs)])
    return tracker


def by_row(views):
    return {v.row: v.id for v in views if v.row is not None}


def test_filter_constant_velocity_and_process_noise():
    filt = ConstantVelocity(box())
    filt.x[7:] = [1.0, -0.2, 2.0]
    p0 = filt.P.copy()
    pred = filt.predict()
    np.testing.assert_allclose([pred.x, pred.y, pred.z], [1.0, 1.4, 22.0])
    np.testing.assert_allclose(filt.P, F @ p0 @ F.T + Q)
    assert filt.update(pred) == pred
    assert filt.P[0, 0] < p0[0, 0]


def test_covariance_symmetric_and_psd_across_gaps():
    filt = ConstantVelocity(box())
    for frame in range(1, 81):
        filt.predict()
        if frame % 7 < 4:
            filt.update(box(0.3 * frame, 20 + 0.6 * frame, 0.01 * frame))
        np.testing.assert_allclose(filt.P, filt.P.T, atol=1e-13)
        assert np.linalg.eigvalsh(filt.P).min() >= -1e-12
    np.testing.assert_allclose(filt.x[[7, 9]], [0.3, 0.6], atol=1e-4)


def test_mahalanobis_xz_uses_full_covariance_and_measurement_noise():
    filt = ConstantVelocity(box())
    filt.P[0, 0], filt.P[2, 2] = 4 - R[0, 0], 3 - R[2, 2]
    filt.P[0, 2] = filt.P[2, 0] = 1
    # S = [[4,1],[1,3]], v = [2,-1]. Exact quadratic form: 20 / 11.
    assert filt.mahalanobis2(box(2, 19)) == pytest.approx(20/11)
    assert filt.mahalanobis2(replace(box(), y=99)) == 0.0


@pytest.mark.parametrize("a,b", [(pi - 0.02, -pi + 0.02), (0.02, pi + 0.02),
                                  (-pi + 0.02, pi - 0.02), (0.1, 0.1 - pi)])
def test_wrapped_and_equivalent_yaws(a, b):
    filt = ConstantVelocity(box(yaw=a))
    filt.predict()
    updated = filt.update(box(yaw=b))
    assert -pi <= updated.yaw < pi
    assert abs(wrap(updated.yaw - a)) < 0.041


def test_tentative_dead_then_confirm_lost_reactivate_and_reset():
    tr = Tracker("E1")
    assert tr.step(0, []) == []
    assert tr.step(1, [det(1)])[0].state == "tentative"
    assert tr.step(2, []) == []
    assert tr.last_events[0]["reason"] == "unconfirmed_miss"
    assert tr.step(3, [det(3)])[0].id == 2
    assert tr.step(4, [det(4)])[0].state == "confirmed"
    lost, = tr.step(5, [])
    assert (lost.state, lost.missed, lost.row) == ("lost", 1, None)
    revived, = tr.step(6, [det(6, row=45)])
    assert (revived.id, revived.state, revived.missed, revived.row) == (2, "confirmed", 0, 45)
    assert tr.last_events[-1]["event"] == "reactivated"
    tr.reset()
    assert tr.step(0, [det(0)])[0].id == 1


@pytest.mark.parametrize("method,limit", [("E1", 1), ("E2", 10), ("E3", 10),
                                          ("E4", 10), ("E5", 10)])
def test_exact_retention_limit_and_expiry(method, limit):
    tr = established(method)
    for f in range(2, limit + 2):
        v, = tr.step(f, [])
        assert v.id == 1 and v.missed == f - 1 and v.row is None
    branch = tr.clone()
    assert tr.step(limit + 2, [det(limit + 2)])[0].id == 1
    assert branch.step(limit + 2, []) == []
    assert branch.last_events[0]["reason"] == "expired"
    assert branch.step(limit + 3, [det(limit + 3)])[0].id == 2


def test_active_first_changes_contested_match():
    # Track 1 was at x=0, track 2 at x=3.8. Only track 2 is visible at frame 2.
    # At frame 3 the single detection slightly favours track 1 by IoU.
    for method, winner in (("E2", 1), ("E3", 2), ("E4", 2), ("E5", 2)):
        tr = established(method, (0, 3.8))
        tr.step(2, [det(2, 3.8)])
        assert by_row(tr.step(3, [det(3, 1.7)])) == {1: winner}


def test_second_motion_pass_reaches_nonoverlap():
    for method, winner in (("E3", 2), ("E4", 1), ("E5", 1)):
        tr = established(method)
        for f in range(2, 8):
            tr.step(f, [])
        # A 2.1 m displacement along z exceeds box width, so BEV IoU is zero.
        assert by_row(tr.step(8, [det(8, z=22.1)])) == {1: winner}


@pytest.mark.parametrize("kwargs,config,why", [
    ({"x": 5.1}, {}, "distance"),
    ({"length": 6.1}, {}, "size"),
    ({"x": 1.0}, {"maha_max": 0.001}, "mahalanobis"),
])
def test_single_candidate_still_needs_absolute_gates(kwargs, config, why):
    tr = established("E5", **config)
    tr.step(2, [])
    assert by_row(tr.step(3, [det(3, **kwargs)])) == {1: 2}
    assert any(e["reason"] == why for e in tr.last_events)


@pytest.mark.parametrize("orig,new,reason", [
    ((0.0,), (-0.25, 0.25), "ambiguous_track"),
    ((-0.25, 0.25), (0.0,), "ambiguous_detection"),
    ((-0.05, 0.05), (-0.05, 0.05), "ambiguous_both"),
])
def test_bidirectional_ambiguity_only_in_e5(orig, new, reason):
    for method in ("E4", "E5"):
        tr = established(method, orig)
        tr.step(2, [])
        out = tr.step(3, [det(3, x, i+1) for i, x in enumerate(new)])
        reused = any(v.id <= len(orig) and v.row is not None for v in out)
        assert reused == (method == "E4")
        assert any(e["reason"] == reason for e in tr.last_events) == (method == "E5")
        json.dumps(tr.last_events, allow_nan=False)


def test_cloned_history_is_independent_and_replayable():
    tr = established("E5")
    other = tr.clone()
    other.last_events[0]["reason"] = "modified"
    assert tr.last_events[0]["reason"] != "modified"
    assert tr.step(2, [det(2, 0.8)]) == other.step(2, [det(2, 0.8)])
    assert tr.step(3, [det(3, 1.6)])[0].state == "confirmed"
    assert other.step(3, [])[0].state == "lost"
    assert other._tracks[0].kf.P[0, 0] > tr._tracks[0].kf.P[0, 0]


def test_two_cars_cross_with_reversed_detection_order():
    tr = Tracker("E5")
    for f in range(10):
        x = -4.5 + f
        a, b = det(f, x, 10), det(f, -x, 20)
        obs = [b, a] if f % 2 else [a, b]
        assert by_row(tr.step(f, obs)) == {10: 1, 20: 2}


def test_invalid_frame_and_nonfinite_data_are_atomic():
    tr = established("E5")
    for bad in (det(2, float("nan")), det(2, length=0), det(2, yaw=float("inf")),
                replace(det(2), score=float("nan")), det(3)):
        with pytest.raises(ValueError):
            tr.step(2, [bad])
    with pytest.raises(ValueError):
        tr.step(2, [det(2), det(2)])
    with pytest.raises(ValueError):
        tr.step(4, [])
    assert tr.step(2, [det(2)])[0].hits == 3


def test_custom_thresholds_and_missing_frames():
    tr = Tracker("E2", {"score_min": 4.1, "min_hits": 1})
    assert tr.step(7, [det(7)]) == []
    assert tr.step(8, [replace(det(8), score=4.1)])[0].state == "confirmed"
    with pytest.raises(ValueError):
        Tracker("E6")
    with pytest.raises(ValueError):
        Tracker("E5", {"long_age": -1})
