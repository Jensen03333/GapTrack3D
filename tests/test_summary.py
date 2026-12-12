"""Check micro-averaging, paired contrasts and empty experimental cells."""
from collections import defaultdict

import pytest

from tools.summarize import describe, paired, tables


def result(status, wait=0):
    return dict(status=status, old_id="" if status == "unbuilt" else "8",
                wait=str(wait) if status == "recovered" else "",
                created="2", rejected="4", ambiguous="1")


def test_binary_pairs_distinguish_recovery_and_avoided_theft():
    sample = [{"E5": result(a), "E2": result(b)} for a, b in (
        ("recovered", "recovered"), ("wrong", "recovered"),
        ("recovered", "wrong"), ("recovered", "missed"), ("unbuilt", "wrong"))]
    s = paired(sample, "E2")
    assert (s["wins"], s["losses"], s["ties"]) == (2, 1, 2)
    assert (s["wrong_avoided"], s["wrong_added"], s["wrong_ties"]) == (2, 1, 2)
    assert (s["delta_recovered_pp"], s["delta_wrong_pp"]) == (20, -20)
    assert describe(sample, "E5")["coverage"] == pytest.approx(.8)


def test_empty_cell_and_no_success_do_not_imply_zero_wait():
    assert paired([], "E4")["delta_wrong_pp"] == "N/A"
    assert describe([], "E5")["recovered_rate"] == "N/A"
    failed = describe([{"E5": result("missed")}], "E5")
    assert failed["recovered_rate"] == 0
    assert failed["wait_mean"] == failed["wait_p50"] == "N/A"


def test_shared_population_requires_all_five_ids_and_latency_pools_frames():
    methods = ["E1", "E2", "E3", "E4", "E5"]
    cfg = dict(dev=["A", "B"], holdout=["C"], methods=methods, thresholds=[.5], gaps=[1])
    groups = defaultdict(list)
    groups["A", .5, 1] = [
        {m: result("recovered", 1) for m in methods},
        {m: result("unbuilt" if m == "E1" else "recovered", 2) for m in methods},
    ]
    raw = {(s, .5, m): dict(tp=1, fn=0 if s == "A" else 2)
           for m in methods for s in "ABC"}
    speed = {(s, m): {0: (4, 1.)} for m in methods for s in "ABC"}
    for m in methods:
        speed["B", m] = {i: (2, 10.) for i in range(3)}
    reports = tables(cfg, groups, raw, speed)
    for name, records in reports.items():
        aggregate = [r for r in records if r["split"] == "dev" and r["seq"] == "ALL"]
        if name == "summary.csv":
            assert {r["n"] for r in aggregate if r["subset"] == "common"} == {1}
            assert {r["n"] for r in aggregate if r["subset"] == "all"} == {2}
            assert all(r["n"] == 0 for r in records if r["seq"] == "C")
        elif name == "paired.csv":
            assert {r["n"] for r in aggregate if r["subset"] == "common"} == {1}
        elif name == "original_summary.csv":
            assert all(r["recall"] == .5 for r in aggregate)
        elif name == "latency_summary.csv":
            assert all(r["p50_ms"] == 10 and r["detections"] == 10 for r in aggregate)
