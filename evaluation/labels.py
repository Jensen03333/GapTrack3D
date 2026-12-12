"""Offline only. The tracker has no import path into this module."""
from pathlib import Path
from math import isfinite
from gaptrack.types import Box, GT
from gaptrack.data import read_map


def read_labels(root: Path, seq: str) -> dict[int, list[GT]]:
    labels = {i: [] for i in read_map(root)[seq]}
    path = root / 'scripts/KITTI/label' / f'{seq}.txt'
    seen = set()
    for n, line in enumerate(path.read_text(encoding='ascii').splitlines(), 1):
        a = line.split()
        if len(a) != 17:
            raise ValueError(f'{path} line {n}: expected 17 fields')
        f, tid, kind = int(a[0]), int(a[1]), a[2]
        vals = tuple(map(float, a[3:]))
        tr, occ, alpha, x1,y1,x2,y2,h,w,l,x,y,z,ry = vals
        if f not in labels or not all(map(isfinite, vals)):
            raise ValueError(f'{path} line {n}: bad frame or value')
        if kind == 'DontCare':
            b = None
        else:
            if tid < 0 or (f, tid) in seen or min(h,w,l) <= 0:
                raise ValueError(f'{path} line {n}: bad id or size')
            seen.add((f,tid))
            b = Box(x,y,z,ry,l,w,h)
        labels[f].append(GT(f,tid,kind,tr,int(occ),(x1,y1,x2,y2),b,alpha))
    return labels
