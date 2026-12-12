"""Paired trial. Run raw trajectories once and branch from unchanged prefixes."""
from context import ROOT, REPORT, DATA, csv_write, dump, sha
from freeze import check, LOCK
from gaptrack.data import read_detections
from gaptrack.tracker import Tracker
from evaluation.labels import read_labels
from evaluation.replay import evaluate
import numpy as np
import psutil
import gzip
import platform
import time
from threadpoolctl import threadpool_info


def main():
    start=time.monotonic()
    cfg, events=check()
    pool=[(p['internal_api'],p['num_threads']) for p in threadpool_info()]
    print('verified lock',sha(LOCK),'thread pools',pool,flush=True)
    opts=cfg['tracker']
    raw, trials, speed = [],[],[]
    trace_dir=DATA.parent/'GapTrack3D-logs'
    trace_dir.mkdir(exist_ok=True,parents=True)
    # Warm up tiny linear solves, assignment and IoU with 50 development frames.
    warm=read_detections(DATA,'0012',opts['score_min'])
    for m in cfg['methods']:
        tr=Tracker(m,opts)
        for f in range(50):
            tr.step(f,warm[f])
    with gzip.open(trace_dir/'original.jsonl.gz','wt',encoding='utf-8',compresslevel=2) as log:
        for part in ('dev','holdout'):
            for seq in cfg[part]:
                frames = read_detections(DATA,seq,opts['score_min'])
                labels = read_labels(DATA,seq)
                manifests={float(k):v for k,v in events[seq].items()}
                for method in cfg['methods']:
                    scores, controlled, times = evaluate(seq,method,opts,frames,labels,manifests,log)
                    raw.extend(dict(split=part,**s) for s in scores)
                    trials.extend(dict(split=part,**s) for s in controlled)
                    speed.extend(dict(split=part,seq=seq,frame=f,method=method,
                        detections=len(frames[f]),ms=round(lat,6)) for f,lat in zip(frames,times))
                print(part,seq,'frames',len(frames),'interventions',sum(map(len,manifests.values())),
                      'elapsed',round(time.monotonic()-start,2),'s',flush=True)
    csv_write(REPORT/'raw_by_sequence.csv',raw)
    csv_write(REPORT/'event_results.csv',trials)
    csv_write(REPORT/'latency.csv',speed)
    mem=psutil.Process().memory_info()
    runtime=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
        cpu=platform.processor(),logical_cores=psutil.cpu_count(),thread_pools=pool,warmup_per_method=50,
        wall_seconds=round(time.monotonic()-start,3),peak_wset_bytes=getattr(mem,'peak_wset',None),
        lock=sha(LOCK),data_frames=len(speed)//len(cfg['methods']),method_trials=len(trials))
    dump(REPORT/'runtime.json',runtime)
    print(runtime,flush=True)


if __name__=='__main__':
    main()
