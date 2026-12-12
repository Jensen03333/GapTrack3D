"""Verify local text data. No network unless --fetch is explicitly set."""
from context import CFG, DATA, REPORT, SOURCES, sha, csv_write
from gaptrack.data import read_map, read_detections
from evaluation.labels import read_labels
import argparse
import hashlib
import urllib.request


def verify(fetch=False, sample=False):
    nfiles, nbytes = 0,0
    for obj in SOURCES['files']:
        if sample and obj['path'].endswith('.txt') and not obj['path'].endswith('0012.txt'):
            continue
        p = (DATA / obj['path']).resolve()
        if not p.is_relative_to(DATA):
            raise ValueError('path outside data root')
        if fetch and not p.exists():
            link = f"https://raw.githubusercontent.com/{SOURCES['repository']}/{SOURCES['commit']}/{obj['path']}"
            with urllib.request.urlopen(link, timeout=30) as r:
                payload = r.read(obj['bytes']+1)
            if hashlib.sha256(payload).hexdigest() != obj['sha256']:
                raise ValueError(f'bad download {link}')
            p.parent.mkdir(exist_ok=True,parents=True)
            with p.open('xb') as f:
                f.write(payload)
        if not p.exists():
            raise FileNotFoundError(f'{p} missing, see README and tools/data_check.py --fetch')
        raw = p.read_bytes()
        blob = hashlib.sha1(f'blob {len(raw)}'.encode('ascii') + bytes([0]) + raw).hexdigest()
        if (len(raw), len(raw.splitlines()), sha(p), blob) != (obj['bytes'],obj['lines'],obj['sha256'],obj['git_blob']):
            raise ValueError(f'failed integrity check: {p}')
        nfiles += 1
        nbytes += len(raw)
    return nfiles,nbytes


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fetch', action='store_true', help='fetch only missing pinned texts after reviewing the data terms')
    ap.add_argument('--sample', action='store_true', help='only check 0012 and the seqmap')
    args=ap.parse_args()
    files,size=verify(args.fetch,args.sample)
    seqs=read_map(DATA)
    rows=[]
    for seq in (['0012'] if args.sample else CFG['dev']+CFG['holdout']):
        raw=read_detections(DATA,seq,float('-inf'))
        labels=read_labels(DATA,seq)
        scores=[d.score for boxes in raw.values() for d in boxes]
        flags=[g.kind for boxes in labels.values() for g in boxes]
        row=dict(seq=seq,first=min(raw),last=max(raw),frames=len(raw),detections=len(scores),
            retained=sum(s>=CFG['tracker']['score_min'] for s in scores),score_min=min(scores),score_max=max(scores),
            annotations=len(flags),cars=flags.count('Car'),dontcare=flags.count('DontCare'),
            empty_detections=sum(not a for a in raw.values()),last_det=max(f for f,v in raw.items() if v),
            last_label=max(f for f,v in labels.items() if v))
        rows.append(row)
        print(seq, row['frames'], row['detections'], row['annotations'], row['last_det'], row['last_label'])
    if not args.sample:
        csv_write(REPORT/'data_check.csv',rows)
    print(f'OK {files} files / {size} bytes / {len(rows)} sequences / {sum(r["frames"] for r in rows)} frame slots')
