"""Small counterexamples for the offline evaluator, without any dataset."""
from dataclasses import replace
import json

import pytest

from evaluation.protocol import prepare, score_event, score_original
from gaptrack.types import Box, Detection, GT, View


def scene(n=8, targets=(1,)):
    frames, refs = {}, {}
    for t in range(n):
        frames[t], refs[t] = [], []
        for k in targets:
            b = Box(10.0 * k, 1.5, 20 + t / 5, 0., 4., 2., 1.5)
            rect = (k * 100., 0., k * 100. + 80., 40.)
            frames[t].append(Detection(t, 10 * t + k, b, 3., rect))
            refs[t].append(GT(t, k, "Car", 0., 0, rect, b))
    return frames, refs


def track(det, identity=7):
    return View(identity, det.box, det.row, "confirmed", 0, 4)


def test_manifest_has_no_tracker_dependency_and_is_repeatable():
    frames, refs = scene(50)
    events, audit = prepare("X", frames, refs, .5, 123, 5)
    assert len(events) == 20
    assert json.loads(json.dumps(events)) == events
    assert (events, audit) == prepare("X", frames, refs, .5, 123, 5)
    assert events != prepare("X", frames, refs, .5, 456, 5)[0]
    assert sum(map(len, frames.values())) == 50
    for event in events:
        t, g = event["start"], event["gap"]
        assert event["pre_row"] == frames[t - 1][0].row
        assert event["rows"] == [frames[i][0].row for i in range(t, t + g)]
        assert event["post_rows"] == [frames[i][0].row for i in range(t + g, t + g + 3)]
        assert audit[str(g)]["eligible"] == 50 - g - 3
        assert audit[str(g)]["unsampled"] + 5 == audit[str(g)]["eligible"]
    assert prepare("X", frames, refs, .5, 123, 0)[0] == []


@pytest.mark.parametrize("reason", ["visibility", "missing_gt", "unmatched", "ambiguous", "dontcare"])
def test_exclusion_counts_are_mutually_exclusive(reason):
    # With five frames there is exactly one complete one-frame gap candidate.
    frames, refs = scene(5)
    if reason == "visibility":
        refs[2][0] = replace(refs[2][0], occ=2)
    elif reason == "missing_gt":
        refs[2] = []
    elif reason == "unmatched":
        frames[2] = []
    elif reason == "ambiguous":
        frames[2].append(replace(frames[2][0], row=99))
    else:
        refs[2].append(GT(2, -1, "DontCare", -1, -1, (100., 0., 140., 40.), None))
    events, audit = prepare("X", frames, refs, .5, 0, 24)
    assert not events
    assert audit["1"][reason] == 1
    assert audit["1"]["boundary"] + 1 == audit["1"]["anchors"]


def test_only_current_confirmed_observations_count_and_fragmentation_is_once_per_run():
    frames, refs = scene(7)
    out = {t: [track(dets[0])] for t, dets in frames.items()}
    out[0][0] = replace(out[0][0], state="tentative")
    out[2][0] = replace(out[2][0], state="lost", row=None)
    out[3][0] = replace(out[3][0], row=None)
    for t in (4, 5):
        out[t] = [track(frames[t][0], 11)]
    out[6] = []
    s = score_original(out, frames, refs, .5)
    assert (s["tp"], s["fn"], s["frag"], s["idsw"], s["fp"]) == (3, 4, 1, 1, 0)
    assert s["recall"] == pytest.approx(3 / 7)
    assert score_original({0: []}, {0: []}, {0: []}, .5)["recall"] is None


def test_dontcare_van_and_severe_car_ignore_only_unmatched_views():
    frames, refs = scene(1, (1, 2, 3, 4, 5))
    refs[0][1] = replace(refs[0][1], kind="Van")
    refs[0][2] = replace(refs[0][2], occ=2)
    refs[0][3] = replace(refs[0][3], kind="Cyclist")
    refs[0][4] = replace(refs[0][4], kind="DontCare", tid=-1, box=None)
    # A valid Car match wins over an overlapping ignore zone.
    refs[0].append(replace(refs[0][0], kind="DontCare", tid=-1, box=None))
    out = {0: [track(d, d.row) for d in frames[0]]}
    s = score_original(out, frames, refs, .5)
    assert (s["tp"], s["fp"], s["ignored"], s["ignored_refs"]) == (1, 1, 3, 1)


def test_one_to_one_no_double_credit_and_no_ignored_interval_fragment():
    frames, refs = scene(3)
    out = {t: [track(dets[0])] for t, dets in frames.items()}
    refs[1][0] = replace(refs[1][0], trunc=2)
    out[1] = []
    out[2].append(track(frames[2][0], 9))
    s = score_original(out, frames, refs, .5)
    assert (s["tp"], s["fp"], s["frag"], s["fn"]) == (2, 1, 0, 0)


def case():
    frames, refs = scene(5, (1, 2))
    events, _ = prepare("X", frames, refs, .5, 42, 24)
    event = next(e for e in events if e["tid"] == 1)
    out = {t: [] for t in frames}
    out[0] = [track(frames[0][0])]
    return event, out, frames, refs


def test_theft_after_recovery_has_priority_and_does_not_report_a_wait():
    event, out, frames, refs = case()
    out[3] = [track(frames[3][0])]
    score = score_event(event, out, frames, refs, .5)
    assert (score["status"], score["wait"], score["old_id"]) == ("recovered", 1, 7)
    out[4] = [track(frames[4][1]), track(frames[4][0], 18)]
    score = score_event(event, out, frames, refs, .5)
    assert (score["status"], score["wrong_tid"], score["wrong_frame"], score["wait"]) == (
        "wrong", 2, 4, None)


def test_a_prediction_or_new_identity_does_not_count_as_recovery():
    event, out, frames, refs = case()
    out[2] = [replace(track(frames[2][0]), state="lost", row=None)]
    out[3] = [track(frames[3][0], 99)]
    assert score_event(event, out, frames, refs, .5)["status"] == "missed"
    out[0] = [replace(track(frames[0][0]), state="tentative")]
    score = score_event(event, out, frames, refs, .5)
    assert (score["status"], score["old_id"]) == ("unbuilt", None)


def test_geometry_and_source_must_agree_and_threshold_is_fixed():
    event, out, frames, refs = case()
    # A correctly placed filtered prediction with an unrelated observation is insufficient.
    out[2] = [replace(track(frames[2][0]), row=frames[2][1].row)]
    assert score_event(event, out, frames, refs, .5)["status"] == "uncertain"
    with pytest.raises(ValueError):
        score_event(event, out, frames, refs, .25)
    del out[2]
    assert score_event(event, out, frames, refs, .5)["status"] == "uncertain"
