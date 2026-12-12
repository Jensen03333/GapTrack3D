"""Causal E1–E5 tracking. Inputs are frame-local detections only."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Integral

import numpy as np

from .geometry import assign, bev_iou
from .kalman import ConstantVelocity
from .types import Box, Detection, View

DEFAULTS = dict(iou_min=0.1, short_age=1, long_age=10, min_hits=2, maha_max=9.21,
                distance_max=5.0, size_ratio=1.5, ambiguity=0.7, score_min=0.0)


@dataclass(slots=True)
class _Track:
    id: int
    kf: ConstantVelocity
    state: str
    missed: int = 0
    hits: int = 1

    def clone(self):
        return _Track(self.id, self.kf.clone(), self.state, self.missed, self.hits)


def _ambiguous(costs: np.ndarray, margin: float) -> bool:
    """Compare distinct alternatives, ignoring candidates outside absolute gates."""
    valid = costs[np.isfinite(costs)]
    if valid.size < 2:
        return False
    best = np.partition(valid, 1)
    return bool(best[1] - best[0] < margin)


class Tracker:
    """Each call consumes exactly one frame, including frames with no detections.

    All alive states are returned for offline inspection. Only a confirmed View
    with a non-None row represents an observation-backed tracking output.
    """

    def __init__(self, method: str, config: dict | None = None):
        if method not in ("E1", "E2", "E3", "E4", "E5"):
            raise ValueError(f"Unknown method {method!r}")
        self.method = method
        c = self.config = {**DEFAULTS, **(config or {})}
        if not all(isfinite(c[k]) for k in DEFAULTS):
            raise ValueError("Thresholds must be finite")
        if not all(isinstance(c[k], Integral) for k in ("short_age", "long_age", "min_hits")):
            raise ValueError("Ages and min_hits must be integers")
        if not (0 <= c["short_age"] <= c["long_age"] and c["min_hits"] >= 1
                and 0 < c["iou_min"] <= 1 and c["size_ratio"] >= 1
                and min(c["ambiguity"], c["maha_max"], c["distance_max"]) >= 0):
            raise ValueError("Invalid tracking thresholds")
        self.max_age = c["short_age" if method == "E1" else "long_age"]
        self.reset()

    def reset(self):
        self._tracks: list[_Track] = []
        self._last_frame = None
        self._next_id = 1
        self.last_events: list[dict] = []

    def clone(self) -> Tracker:
        """Branch from this history without sharing any mutable filtering state."""
        other = object.__new__(Tracker)
        other.method, other.config = self.method, self.config.copy()
        other.max_age = self.max_age
        other._tracks = [t.clone() for t in self._tracks]
        other._last_frame, other._next_id = self._last_frame, self._next_id
        other.last_events = [event.copy() for event in self.last_events]
        return other

    def _log(self, tid, event, reason, row=None, **details):
        self.last_events.append(dict(frame=self._last_frame, id=tid, event=event,
                                     reason=reason, row=row, **details))

    def _motion_cost(self, t: _Track, pred: Box, det: Detection) -> float:
        b, cfg = det.box, self.config
        distance = hypot(pred.x - b.x, pred.z - b.z)
        if distance > cfg["distance_max"]:
            self._log(t.id, "rejected", "distance", det.row, distance=distance)
            return np.inf
        ratio = max(pred.l / b.l, b.l / pred.l, pred.w / b.w, b.w / pred.w,
                    pred.h / b.h, b.h / pred.h)
        if ratio > cfg["size_ratio"]:
            self._log(t.id, "rejected", "size", det.row, ratio=ratio, distance=distance)
            return np.inf
        d2 = t.kf.mahalanobis2(b)
        if d2 > cfg["maha_max"]:
            self._log(t.id, "rejected", "mahalanobis", det.row, cost=d2, distance=distance)
            return np.inf
        self._log(t.id, "candidate", "motion", det.row, cost=d2, distance=distance)
        return d2

    def _assign(self, indices, available, predictions, detections, stage):
        """Build a rectangular gated matrix for one pass. Results use original indices."""
        if not indices or not available:
            return {}
        c = np.full((len(indices), len(available)), np.inf)
        for i, k in enumerate(indices):
            t, p = self._tracks[k], predictions[k]
            for j, m in enumerate(available):
                d = detections[m]
                if stage == "motion":
                    c[i, j] = self._motion_cost(t, p, d)
                    continue
                overlap = float(bev_iou(p, d.box))
                if overlap >= self.config["iou_min"]:
                    c[i, j] = 1.0 - overlap
                    self._log(t.id, "candidate", stage, d.row, cost=1.0-overlap, iou=overlap)
                elif overlap > 0 or t.state == "lost":
                    self._log(t.id, "rejected", "low_iou", d.row, iou=overlap)
        if self.method == "E5" and stage == "motion":
            # Compute both masks from the same feasible graph before removing edges.
            margin = self.config["ambiguity"]
            ambiguous_tracks = [_ambiguous(row, margin) for row in c]
            ambiguous_dets = [_ambiguous(col, margin) for col in c.T]
            for i, j in zip(*np.where(np.isfinite(c))):
                if ambiguous_tracks[i] or ambiguous_dets[j]:
                    which = ("both" if ambiguous_tracks[i] and ambiguous_dets[j]
                             else "track" if ambiguous_tracks[i] else "detection")
                    self._log(self._tracks[indices[i]].id, "rejected", "ambiguous_" + which,
                              detections[available[j]].row, cost=float(c[i, j]))
                    c[i, j] = np.inf
        pairs = assign(c)
        matched = {indices[i]: (available[j], float(c[i, j]), stage) for i, j in pairs}
        if stage == "motion":
            chosen = set(pairs)
            for i, j in zip(*np.where(np.isfinite(c))):
                if (i, j) not in chosen:
                    self._log(self._tracks[indices[i]].id, "rejected", "competition",
                              detections[available[j]].row, cost=float(c[i, j]))
        return matched

    def _validate(self, frame, detections):
        if not isinstance(frame, Integral) or frame < 0:
            raise ValueError("Frame must be a non-negative integer")
        if self._last_frame is not None and frame != self._last_frame + 1:
            raise ValueError("Feed consecutive frames including empty ones, or reset a sequence")
        seen = set()
        for d in detections:
            if d.frame != frame or d.row in seen or d.row is None:
                raise ValueError("Detection must belong to this frame and have a unique row")
            seen.add(d.row)
            b = d.box
            if not all(map(isfinite, (b.x, b.y, b.z, b.yaw, b.l, b.w, b.h,
                                      d.score, d.alpha, *d.bbox))) or min(b.l, b.w, b.h) <= 0:
                raise ValueError("Invalid detection geometry or score")

    def step(self, frame: int, detections: list[Detection]) -> list[View]:
        self._validate(frame, detections)
        self._last_frame = int(frame)
        self.last_events = []
        detections = [d for d in detections if d.score >= self.config["score_min"]]
        pred = [t.kf.predict() for t in self._tracks]
        available = list(range(len(detections)))
        if self.method in ("E1", "E2"):
            matches = self._assign(list(range(len(pred))), available, pred, detections, "joint_iou")
        else:
            active = [i for i, t in enumerate(self._tracks) if t.state != "lost"]
            lost = [i for i, t in enumerate(self._tracks) if t.state == "lost"]
            matches = self._assign(active, available, pred, detections, "active_iou")
            consumed = {v[0] for v in matches.values()}
            remaining = [j for j in available if j not in consumed]
            stage = "lost_iou" if self.method == "E3" else "motion"
            matches.update(self._assign(lost, remaining, pred, detections, stage))

        used = {v[0] for v in matches.values()}
        survivors, views = [], []
        for i, t in enumerate(self._tracks):
            row = None
            if i in matches:
                j, cost, stage = matches[i]
                row = detections[j].row
                box = t.kf.update(detections[j].box)
                t.hits += 1
                t.missed = 0
                old_state = t.state
                if t.hits >= self.config["min_hits"]:
                    t.state = "confirmed"
                event = ("reactivated" if old_state == "lost" else
                         "confirmed" if old_state != t.state else "matched")
                self._log(t.id, event, stage, row, cost=cost)
            else:
                t.missed += 1
                if t.state == "tentative" or t.missed > self.max_age:
                    reason = "unconfirmed_miss" if t.state == "tentative" else "expired"
                    t.state = "terminated"
                    self._log(t.id, "terminated", reason, missed=t.missed)
                    continue
                if t.state != "lost":
                    self._log(t.id, "lost", "unmatched")
                t.state = "lost"
                box = pred[i]
            survivors.append(t)
            views.append(View(t.id, box, row, t.state, t.missed, t.hits, pred[i]))

        for j, d in enumerate(detections):
            if j in used:
                continue
            state = "confirmed" if self.config["min_hits"] == 1 else "tentative"
            t = _Track(self._next_id, ConstantVelocity(d.box), state)
            self._next_id += 1
            self._log(t.id, "created", "unassigned_detection", d.row, state=state)
            survivors.append(t)
            views.append(View(t.id, t.kf.box(), d.row, t.state, 0, 1, None))
        self._tracks = survivors
        return views
