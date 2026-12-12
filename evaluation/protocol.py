"""Internal Car metrics and deterministic single-target gap experiments.

The tracker sees only detections. This module owns all reference identities and
never needs the tracker's internal state. See reports/SCORING.md for conventions.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from typing import Sequence

import numpy as np

from gaptrack.geometry import assign, iou3d
from gaptrack.types import BBox, Detection, GT, View

GAPS = (1, 3, 5, 10)
WINDOW = 3


def _eligible(g: GT) -> bool:
    return (g.kind == "Car" and g.tid >= 0 and g.box is not None
            and 0 <= g.occ <= 1 and 0 <= g.trunc <= 1)


def _covered(rect: BBox, zones: Sequence[BBox]) -> bool:
    """Intersection over detection area. DontCare has no meaningful 3-D box."""
    x1, y1, x2, y2 = rect
    area = (x2 - x1) * (y2 - y1)
    if x1 >= x2 or y1 >= y2:
        return False
    for a, b, c, d in zones:
        w = min(x2, c) - max(x1, a)
        h = min(y2, d) - max(y1, b)
        if w > 0 and h > 0 and w * h >= 0.5 * area:
            return True
    return False


def _match(objects: Sequence[Detection | View], cars: Sequence[GT], threshold: float):
    """Match eligible ground truth to observed boxes. Return pairs and feasible edges."""
    cost = np.full((len(cars), len(objects)), np.inf)
    if not cars or not objects:
        return [], cost
    for i, car in enumerate(cars):
        for j, obj in enumerate(objects):
            overlap = iou3d(car.box, obj.box)
            if overlap >= threshold:
                cost[i, j] = 1.0 - overlap
    return assign(cost), cost


def _observed(views: list[View]) -> list[View]:
    return [v for v in views if v.state == "confirmed" and v.row is not None]


def _check_threshold(threshold: float):
    if not 0.0 < threshold <= 1.0:
        raise ValueError("3D IoU threshold must be in (0, 1]")


def _row_index(frames, labels, threshold):
    """Index one reason OR one unambiguous matched row per annotated Car frame."""
    index = {}
    for frame in sorted(frames):
        refs = labels.get(frame, [])
        cars = [g for g in refs if _eligible(g)]
        zones = [g.bbox for g in refs if g.kind == "DontCare"]
        dets = frames[frame]
        for g in refs:
            if g.kind != "Car" or g.tid < 0:
                continue
            key = (frame, g.tid)
            if key in index:
                raise ValueError(f"duplicate Car reference at {key}")
            index[key] = "unmatched" if _eligible(g) else "visibility"
        matches, cost = _match(dets, cars, threshold)
        feasible = np.isfinite(cost)
        for i, j in matches:
            key = (frame, cars[i].tid)
            if feasible[i, :].sum() > 1 or feasible[:, j].sum() > 1:
                index[key] = "ambiguous"
            elif _covered(dets[j].bbox, zones):
                index[key] = "dontcare"
            else:
                index[key] = int(dets[j].row)
    return index


def prepare(seq: str, frames: dict[int, list[Detection]], labels: dict[int, list[GT]],
            threshold: float, seed: int, cap: int) -> tuple[list[dict], dict]:
    """Build manifests before running any tracker. A row number refers to the source file."""
    _check_threshold(threshold)
    if cap < 0:
        raise ValueError("cap must be nonnegative")
    index = _row_index(frames, labels, threshold)
    events, exclusions = [], {}
    for gap in GAPS:
        counts = Counter(dict.fromkeys(("boundary", "missing_gt", "visibility",
                                        "unmatched", "ambiguous", "dontcare"), 0))
        pool = []
        for pre, tid in sorted(index):
            start, reappear = pre + 1, pre + 1 + gap
            span = range(pre, reappear + WINDOW)
            if any(t not in frames for t in span):
                counts["boundary"] += 1
                continue
            rows = [index.get((t, tid), "missing_gt") for t in span]
            reason = next((r for r in rows if isinstance(r, str)), None)
            if reason is not None:
                counts[reason] += 1
                continue
            # Stable random priority keeps shared events comparable across thresholds.
            key = f"{seed}|{seq}|{tid}|{start}|{gap}".encode("ascii")
            pool.append((sha256(key).digest(), {
                "seq": seq, "tid": int(tid), "start": start, "end": reappear - 1,
                "gap": gap, "rows": rows[1:gap + 1], "seed": seed,
                "reappear": reappear, "pre_row": rows[0], "post_rows": rows[-WINDOW:],
                "threshold": threshold,
            }))
        pool.sort(key=lambda item: item[0])
        sampled = [event for _, event in pool[:cap]]
        events.extend(sorted(sampled, key=lambda e: (e["start"], e["tid"])))
        exclusions[str(gap)] = dict(counts, anchors=len(index), eligible=len(pool),
                                    unsampled=len(pool) - len(sampled), selected=len(sampled))
    return events, exclusions


def score_original(outputs: dict[int, list[View]], frames: dict[int, list[Detection]],
                   labels: dict[int, list[GT]], threshold: float) -> dict:
    """One-sequence internal metrics. Skip ignored references in the identity history."""
    _check_threshold(threshold)
    last_id, broken = {}, set()
    tp = fp = fn = idsw = frag = ignored = ignored_refs = 0
    for frame in sorted(frames):
        refs = labels.get(frame, [])
        cars = [g for g in refs if _eligible(g)]
        ignored_refs += sum(g.kind == "Car" for g in refs) - len(cars)
        views = _observed(outputs.get(frame, []))
        pairs, _ = _match(views, cars, threshold)
        tp += len(pairs)
        fn += len(cars) - len(pairs)
        matched_views = {j for _, j in pairs}
        matched_ids = {cars[i].tid: views[j].id for i, j in pairs}
        for g in cars:
            tid = g.tid
            if tid not in matched_ids:
                if tid in last_id:
                    broken.add(tid)
                continue
            if tid in last_id and last_id[tid] != matched_ids[tid]:
                idsw += 1
            if tid in broken:
                frag += 1
                broken.remove(tid)
            last_id[tid] = matched_ids[tid]
        if len(views) == len(pairs):
            continue
        suppress = [g.box for g in refs if g.kind in ("Car", "Van")
                    and not _eligible(g) and g.box is not None]
        zones = [g.bbox for g in refs if g.kind == "DontCare"]
        rectangles = {d.row: d.bbox for d in frames[frame]}
        for j, v in enumerate(views):
            if j in matched_views:
                continue
            if ((v.row in rectangles and _covered(rectangles[v.row], zones))
                    or any(iou3d(v.box, box) >= threshold for box in suppress)):
                ignored += 1
            else:
                fp += 1
    return dict(tp=tp, fp=fp, fn=fn, idsw=idsw, frag=frag, ignored=ignored,
                ignored_refs=ignored_refs, recall=tp / (tp + fn) if tp + fn else None)


def score_event(event: dict, outputs: dict[int, list[View]], frames: dict[int, list[Detection]],
                labels: dict[int, list[GT]], threshold: float) -> dict:
    """Fix the pre-gap ID. Any different matched Car in the window overrides a success."""
    _check_threshold(threshold)
    if event.get("threshold", threshold) != threshold:
        raise ValueError("event and scoring IoU thresholds differ")
    tid, pre = event["tid"], event["start"] - 1
    reappear = event["start"] + event["gap"]
    old_id = None

    def result(status, wait=None, wrong_tid=None, wrong_frame=None):
        return dict(status=status, wait=wait, old_id=old_id,
                    wrong_tid=wrong_tid, wrong_frame=wrong_frame)

    def assess(frame, expected_row):
        refs = [g for g in labels.get(frame, []) if _eligible(g)]
        if frame not in outputs or frame not in frames or not any(g.tid == tid for g in refs):
            return None
        views = _observed(outputs[frame])
        if expected_row is None:  # Support minimal, independently supplied event records.
            candidates, _ = _match(frames[frame], refs, threshold)
            expected_row = next((frames[frame][j].row for i, j in candidates
                                 if refs[i].tid == tid), None)
        if expected_row is None or not any(d.row == expected_row for d in frames[frame]):
            return None
        pairs, _ = _match(views, refs, threshold)
        return views, {views[j].id: refs[i].tid for i, j in pairs}, expected_row

    initial = assess(pre, event.get("pre_row"))
    if initial is None:
        return result("uncertain")
    views, matched, row = initial
    accepted = next((v for v in views if v.row == row), None)
    if accepted is None:
        return result("unbuilt")
    if matched.get(accepted.id) != tid:
        return result("uncertain")
    old_id = int(accepted.id)
    first_success = None
    undecidable = False
    post_rows = event.get("post_rows", [None] * WINDOW)
    for delay in range(WINDOW):
        frame = reappear + delay
        verdict = assess(frame, post_rows[delay])
        if verdict is None:
            undecidable = True
            continue
        views, matched, row = verdict
        track = next((v for v in views if v.id == old_id), None)
        if track is None:
            continue
        assigned = matched.get(old_id)
        if assigned is not None and assigned != tid:
            return result("wrong", wrong_tid=int(assigned), wrong_frame=frame)
        if assigned == tid and track.row == row:
            if first_success is None:
                first_success = delay
        else:
            undecidable = True
    if first_success is not None:
        return result("recovered", wait=first_success)
    return result("uncertain" if undecidable else "missed")
