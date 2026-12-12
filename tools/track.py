"""Run one stream with no ground truth, no evaluation and no intervention manifest."""
from context import DATA, ROOT, load
from gaptrack.data import read_detections
from gaptrack.tracker import Tracker
from dataclasses import asdict
import argparse
import json
from pathlib import Path


def track(root,seq,method,config):
    tr=Tracker(method,config)
    for f,obs in read_detections(root,seq,config['score_min']).items():
        views=tr.step(f,obs)
        emitted=[asdict(v) for v in views if v.state=='confirmed' and v.row is not None]
        yield dict(frame=f,observations=len(obs),tracks=emitted,events=tr.last_events)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seq',default='0012')
    p.add_argument('--method',default='E5',choices=['E1','E2','E3','E4','E5'])
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--out',type=Path,help='optional JSON Lines record of observed tracks and internal decisions')
    args=p.parse_args()
    config=load(ROOT/'configs/selected.json')['tracker']
    count=observed=empty=0
    if args.out:
        args.out.parent.mkdir(exist_ok=True,parents=True)
    stream=args.out.open('w',encoding='utf-8') if args.out else None
    try:
        for frame in track(args.data,args.seq,args.method,config):
            count+=1
            observed+=len(frame['tracks'])
            empty+=not frame['observations']
            if stream:
                stream.write(json.dumps(frame,allow_nan=False)+'\n')
    finally:
        if stream:
            stream.close()
    print(args.seq,args.method,'frames',count,'empty',empty,'observed track boxes',observed)
