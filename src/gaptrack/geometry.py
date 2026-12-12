"""KITTI x-z oriented rectangles. No dependency on box libraries."""
from __future__ import annotations
from functools import lru_cache
from math import cos, sin, pi
import numpy as np
from scipy.optimize import linear_sum_assignment
from .types import Box


def wrap(yaw: float) -> float:
    return (yaw + pi) % (2 * pi) - pi


@lru_cache(maxsize=4096)
def corners(b: Box) -> tuple[tuple[float, float], ...]:
    """Counterclockwise when z points up. KITTI positive yaw rotates x to -z."""
    c, s = cos(b.yaw), sin(b.yaw)
    ux, uz = 0.5 * b.l * c, -0.5 * b.l * s
    vx, vz = 0.5 * b.w * s, 0.5 * b.w * c
    return ((b.x-ux-vx, b.z-uz-vz), (b.x+ux-vx, b.z+uz-vz),
            (b.x+ux+vx, b.z+uz+vz), (b.x-ux+vx, b.z-uz+vz))


def intersection(a: Box, b: Box) -> float:
    # Disjoint enclosing disks give a conservative early exit even at 45 degrees.
    dx, dz = a.x - b.x, a.z - b.z
    if 2*(dx*dx + dz*dz) >= a.l*a.l + a.w*a.w + b.l*b.l + b.w*b.w:
        return 0.
    pts, clip = corners(a), corners(b)
    # Sutherland-Hodgman clipping against four oriented half planes.
    x0, z0 = clip[-1]
    for x1, z1 in clip:
        ex, ez = x1-x0, z1-z0
        prev_x, prev_z = pts[-1]
        prev = ex*(prev_z-z0) - ez*(prev_x-x0)
        out = []
        for x, z in pts:
            cur = ex*(z-z0) - ez*(x-x0)
            if (prev >= 0) != (cur >= 0):
                t = prev / (prev-cur)
                out.append((prev_x + t*(x-prev_x), prev_z + t*(z-prev_z)))
            if cur >= 0:
                out.append((x, z))
            prev_x, prev_z, prev = x, z, cur
        if len(out) < 3:
            return 0.
        pts, x0, z0 = out, x1, z1
    # Shift the origin to reduce cancellation when both boxes are far away.
    ox, oz = pts[0]
    cross = sum((x-ox)*(v-oz) - (z-oz)*(u-ox)
                for (x, z), (u, v) in zip(pts[1:], pts[2:]))
    return min(abs(cross)*.5, a.l*a.w, b.l*b.w)


def bev_iou(a: Box, b: Box) -> float:
    area = intersection(a, b)
    return area / (a.l*a.w + b.l*b.w - area) if area > 0. else 0.


def iou3d(a: Box, b: Box) -> float:
    height = min(a.y,b.y) - max(a.y-a.h,b.y-b.h)
    if height <= 0.:
        return 0.
    vol = height * intersection(a,b)
    return vol / (a.l*a.w*a.h + b.l*b.w*b.h - vol) if vol > 0. else 0.


def assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """Maximize feasible cardinality first, then minimize finite cost.

    Each row has an unmatched option. A penalty greater than the largest
    possible sum of normalized edge costs makes cardinality lexicographic.
    """
    c = np.asarray(cost, dtype=float)
    if c.ndim != 2:
        raise ValueError("cost must be two-dimensional")
    m, n = c.shape
    if not m or not n:
        return []
    ok = np.isfinite(c)
    if not ok.any():
        return []
    if ok.all():
        r, k = linear_sum_assignment(c)
        return list(zip(r.tolist(), k.tolist()))
    a = np.full((m,n+m), np.inf)
    finite = c[ok]
    lo, hi = finite.min(), finite.max()
    a[:, :n][ok] = (finite-lo) / max(1., hi-lo)
    ids = np.arange(m)
    a[ids, n+ids] = min(m,n) + 1.
    r, k = linear_sum_assignment(a)
    return [(i,j) for i,j in zip(r.tolist(), k.tolist()) if j < n]
