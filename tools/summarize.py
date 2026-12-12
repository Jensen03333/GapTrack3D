"""Validate the frozen experiment, then rebuild four tables without raw KITTI data.

Fractions are in [0, 1]. Paired differences are percentage points, E5 minus
the comparator. ALL pools eligible events (or individual frames) within a split.
"""
from collections import Counter, defaultdict
import csv
from itertools import product
from math import isclose, isfinite
from statistics import mean, median

if __package__:
    from .context import ROOT, REPORT, load, sha, csv_write
else:
    from context import ROOT, REPORT, load, sha, csv_write
import numpy as np

SPLITS = ("dev", "holdout")
STATES = ("recovered", "wrong", "missed", "unbuilt", "uncertain")
NA = "N/A"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (REPORT / name).open(encoding="utf-8-sig", newline="") as fh:
        yield from csv.DictReader(fh)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else NA


def verify_lock():
    lock = ROOT / "configs/frozen.json"
    run = load(REPORT / "runtime.json")
    require(sha(lock) == run["lock"], "runtime and experiment lock differ")
    files = load(lock)["SHA256"]
    require({"configs/selected.json", "reports/interventions.json",
             "reports/exclusions.csv"} <= files.keys(), "incomplete experiment lock")
    for path, digest in files.items():
        require(sha(ROOT / path) == digest, f"frozen input changed: {path}")
    print(f"SHA-256 OK: {len(files)} frozen files, lock {run['lock']}")
    return load(ROOT / "configs/selected.json"), run


def read_events(cfg, split_of, run):
    """Validate every event × method, including buckets with no eligible events."""
    manifest = load(REPORT / "interventions.json")
    require(manifest.keys() == split_of.keys(), "sequence set differs from configuration")
    methods = set(cfg["methods"])
    expected = {}
    counts = Counter()
    for seq, by_threshold in manifest.items():
        require(set(by_threshold) == set(map(str, cfg["thresholds"])), f"thresholds {seq}")
        for level, events in by_threshold.items():
            for e in events:
                g, s = e["gap"], e["start"]
                key = seq, float(level), g, s, e["tid"]
                require(e["seq"] == seq and e["threshold"] == float(level)
                        and g in cfg["gaps"] and e["seed"] == cfg["seed"]
                        and e["end"] == s + g - 1 and e["reappear"] == s + g
                        and len(e["rows"]) == len(set(e["rows"])) == g
                        and len(e["post_rows"]) == cfg["window"]
                        and key not in expected, f"invalid manifest entry {key}")
                expected[key] = {}
                counts[key[:3]] += 1
    pending = set(product(split_of, cfg["thresholds"], cfg["gaps"]))
    for r in rows("exclusions.csv"):
        key = r["seq"], float(r["threshold"]), int(r["gap"])
        require(key in pending and split_of[key[0]] == r["split"], f"exclusions {key}")
        pending.remove(key)
        total = sum(int(r[k]) for k in ("boundary", "missing_gt", "visibility",
                                        "unmatched", "ambiguous", "dontcare", "eligible"))
        require(counts[key] == int(r["selected"]) == min(cfg["cap"], int(r["eligible"]))
                and counts[key] + int(r["unsampled"]) == int(r["eligible"])
                and total == int(r["anchors"]), f"exclusions count mismatch {key}")
    require(not pending, f"missing exclusion groups: {pending}")
    for r in rows("event_results.csv"):
        key = (r["seq"], float(r["threshold"]), int(r["gap"]), int(r["start"]), int(r["tid"]))
        m, state = r["method"], r["status"]
        require(key in expected and m in methods and m not in expected[key]
                and r["split"] == split_of[key[0]], f"extra or repeated trial {key} {m}")
        require(state in STATES and (state == "recovered") == bool(r["wait"])
                and (not r["wait"] or int(r["wait"]) in range(cfg["window"]))
                and ((state == "wrong") == bool(r["wrong_tid"]) == bool(r["wrong_frame"]))
                and (state != "wrong" or (int(r["wrong_tid"]) != key[4]
                     and 0 <= int(r["wrong_frame"]) - key[3] - key[2] < cfg["window"]))
                and (state == "uncertain" or bool(r["old_id"]) == (state != "unbuilt"))
                and 0 <= int(r["ambiguous"]) <= int(r["rejected"]) and int(r["created"]) >= 0,
                f"inconsistent trial outcome {key} {m}")
        expected[key][m] = r
    groups = defaultdict(list)
    for key, trials in expected.items():
        require(trials.keys() == methods, f"missing methods for {key}: {methods - trials.keys()}")
        groups[key[:3]].append(trials)
    require(len(expected) * len(methods) == run["method_trials"], "trial count mismatch")
    print(f"Pairing OK: {len(expected)} events, {run['method_trials']} method trials")
    return groups


def describe(trials, method):
    sample = [event[method] for event in trials]
    n = len(sample)
    freq = Counter(r["status"] for r in sample)
    require(sum(freq[k] for k in STATES) == n, "unclassified trial")
    built = sum(bool(r["old_id"]) for r in sample)
    waits = [int(r["wait"]) for r in sample if r["status"] == "recovered"]
    return dict(method=method, n=n, **{k: freq[k] for k in STATES},
                **{k + "_rate": ratio(freq[k], n) for k in STATES},
                built=built, coverage=ratio(built, n), wait_mean=mean(waits) if waits else NA,
                wait_p50=median(waits) if waits else NA,
                **{k: sum(int(r[k]) for r in sample) for k in ("created", "ambiguous", "rejected")})


def paired(trials, base):
    n = len(trials)
    pairs = Counter((e["E5"]["status"], e[base]["status"]) for e in trials)

    def contrast(state):
        first = sum(v for (a, b), v in pairs.items() if a == state)
        second = sum(v for (a, b), v in pairs.items() if b == state)
        same = pairs[state, state]
        return first, second, ratio(100 * (first - second), n), first - same, second - same

    x, y, delta, wins, losses = contrast("recovered")
    a, b, cost, added, avoided = contrast("wrong")
    return dict(comparison="E5-" + base, n=n, e5_recovered=x, base_recovered=y,
                delta_recovered_pp=delta, e5_wrong=a, base_wrong=b, delta_wrong_pp=cost,
                wins=wins, losses=losses, ties=n - wins - losses,
                wrong_avoided=avoided, wrong_added=added, wrong_ties=n - added - avoided)


def baseline_inputs(cfg, split_of, run):
    meta = {r["seq"]: r for r in rows("data_check.csv")}
    require(meta.keys() == split_of.keys(), "missing frame inventory")
    raw, speed = {}, defaultdict(dict)
    expected = set(product(split_of, cfg["thresholds"], cfg["methods"]))
    for r in rows("raw_by_sequence.csv"):
        seq = r["seq"]
        key = seq, float(r["threshold"]), r["method"]
        require(key in expected and r["split"] == split_of[seq], f"raw row {key}")
        expected.remove(key)
        counts = {k: int(v or 0) for k, v in r.items()
                  if k not in ("seq", "threshold", "method", "split", "recall")}
        positives = counts["tp"] + counts["fn"]
        require(positives + counts["ignored_refs"] == int(meta[seq]["cars"])
                and all(v >= 0 for v in counts.values())
                and (isclose(float(r["recall"]), counts["tp"] / positives)
                     if positives else not r["recall"]), f"raw counts {key}")
        raw[key] = counts
    require(not expected, f"missing original rows: {expected}")
    for r in rows("latency.csv"):
        seq, method = r["seq"], r["method"]
        f, count, ms = int(r["frame"]), int(r["detections"]), float(r["ms"])
        require(seq in split_of and split_of[seq] == r["split"] and method in cfg["methods"]
                and f not in speed[seq, method] and count >= 0 and isfinite(ms) and ms >= 0,
                f"invalid timing {seq} {method} {f}")
        speed[seq, method][f] = (count, ms)
    for seq, info in meta.items():
        timeline = range(int(info["first"]), int(info["last"]) + 1)
        reference = None
        for method in cfg["methods"]:
            sample = speed[seq, method]
            require(sample.keys() == set(timeline) and len(sample) == int(info["frames"]),
                    f"incomplete timing {seq} {method}")
            counts = [sample[f][0] for f in timeline]
            require(sum(counts) == int(info["retained"]) and reference in (None, counts),
                    f"different observation stream {seq} {method}")
            reference = counts
        require(len({r["ignored_refs"] for key, r in raw.items() if key[0] == seq}) == 1,
                f"methods do not use the same scoring targets in {seq}")
    require(sum(int(r["frames"]) for r in meta.values()) == run["data_frames"], "frame count")
    print(f"Original OK: {len(raw)} sequence scores, {sum(map(len, speed.values()))} frame timings")
    return raw, speed


def tables(cfg, groups, raw, speed):
    summary, comparisons, originals, timings = [], [], [], []
    for split in SPLITS:
        for seq in [*cfg[split], "ALL"]:
            scope = cfg[split] if seq == "ALL" else [seq]
            for t in cfg["thresholds"]:
                key = dict(split=split, seq=seq, threshold=t)
                for gap in cfg["gaps"]:
                    group = [e for s in scope for e in groups[s, t, gap]]
                    common = [e for e in group if all(r["old_id"] for r in e.values())]
                    for subset, trials in (("all", group), ("common", common)):
                        index = dict(**key, gap=gap, subset=subset)
                        for method in cfg["methods"]:
                            summary.append(dict(**index, **describe(trials, method)))
                        for base in ("E2", "E4"):
                            comparisons.append(dict(**index, **paired(trials, base)))
                for method in cfg["methods"]:
                    counts = Counter()
                    for s in scope:
                        counts.update(raw[s, t, method])
                    recall = ratio(counts["tp"], counts["tp"] + counts["fn"])
                    originals.append(dict(**key, method=method, **counts, recall=recall))
            for method in cfg["methods"]:
                values = [v for s in scope for v in speed[s, method].values()]
                counts, ms = zip(*values)
                p50, p95 = np.percentile(ms, [50, 95], method="linear")
                timings.append(dict(split=split, seq=seq, method=method, frames=len(ms),
                                    detections=sum(counts), mean_detections=mean(counts),
                                    max_detections=max(counts), p50_ms=round(float(p50), 9),
                                    p95_ms=round(float(p95), 9)))
    return {"summary.csv": summary, "paired.csv": comparisons,
            "original_summary.csv": originals, "latency_summary.csv": timings}


def main():
    cfg, run = verify_lock()
    split_of = {seq: part for part in SPLITS for seq in cfg[part]}
    require(len(split_of) == sum(len(cfg[p]) for p in SPLITS), "overlapping sequences")
    groups = read_events(cfg, split_of, run)
    raw, speed = baseline_inputs(cfg, split_of, run)
    result = tables(cfg, groups, raw, speed)
    for name, values in result.items():
        csv_write(REPORT / name, values)
        print(name, len(values), sha(REPORT / name))
    for r in result["paired.csv"]:
        if (r["split"] == "holdout" and r["seq"] == "ALL" and r["threshold"] == 0.5
                and r["gap"] == cfg["primary_gap"] and r["subset"] == "all"):
            print(r)


if __name__ == "__main__":
    main()
