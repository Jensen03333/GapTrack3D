"""Only observations and the seqmap are visible to the online front end."""
from pathlib import Path
from math import isfinite
from .types import Box, Detection

MAP = 'scripts/KITTI/evaluate_tracking.seqmap.val'
DET = 'data/KITTI/detection/pointrcnn_Car_val'


def read_map(root: Path) -> dict[str, range]:
    result = {}
    for line in (root / MAP).read_text(encoding='ascii').splitlines():
        key, _, start, end = line.split()
        if key in result or int(start) > int(end):
            raise ValueError(f"bad seqmap entry: {key}")
        result[key] = range(int(start), int(end)+1)
    return result


def read_detections(root: Path, seq: str, score_min: float = 0.) -> dict[int,list[Detection]]:
    times = read_map(root)[seq]
    stream = {f: [] for f in times}
    path = root / DET / f'{seq}.txt'
    for row, line in enumerate(path.read_text(encoding='ascii').splitlines(), 1):
        values = line.split(',')
        if len(values) != 15:
            raise ValueError(f"{path} line {row}: expected 15 fields")
        f, kind = int(values[0]), int(values[1])
        vals = tuple(map(float, values[2:]))
        x1,y1,x2,y2,score,h,w,l,x,y,z,yaw,alpha = vals
        if f not in stream or not all(map(isfinite, vals)) or min(h,w,l) <= 0:
            raise ValueError(f"{path} line {row}: invalid frame or box")
        if kind == 2 and score >= score_min:
            stream[f].append(Detection(f,row,Box(x,y,z,yaw,l,w,h),score,(x1,y1,x2,y2),alpha))
    return stream
