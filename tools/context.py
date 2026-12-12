"""Command line environment shared by project tools."""
import os
import sys
from pathlib import Path
import json
import hashlib
import csv

for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
DATA = Path(os.environ.get('GAPTRACK_DATA', ROOT.parent.parent / 'work' / 'GapTrack3D-data')).resolve()
REPORT = ROOT / 'reports'
CFG = json.loads((ROOT / 'configs/experiment.json').read_text(encoding='utf-8'))
SOURCES = json.loads((ROOT / 'configs/sources.json').read_text(encoding='utf-8'))


def dump(path, obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,ensure_ascii=False, indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'No records for {path}')
    path.parent.mkdir(exist_ok=True,parents=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
