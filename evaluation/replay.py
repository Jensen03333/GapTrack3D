"""Each intervention forks from the last untouched state, never from a perturbed run."""
from collections import Counter, defaultdict
import json
import time
from gaptrack.tracker import Tracker
from .protocol import score_event, score_original, WINDOW


def evaluate(seq, method, config, frames, labels, by_threshold, trace=None):
    tracker = Tracker(method, config)
    outputs, controlled, original, times = {}, [], [], []
    schedule = defaultdict(list)
    for threshold, events in by_threshold.items():
        for event in events:
            schedule[event['start']].append((threshold, event))
    counts = Counter()
    for f, observations in frames.items():
        # Before processing f, the tracker state only reflects frames < f.
        for threshold, event in schedule.get(f, ()):
            branch = tracker.clone()
            local = {f-1: outputs[f-1]}
            erased = set(event['rows'])
            removed = 0
            new, rejects = 0, Counter()
            for j in range(f, f+event['gap']+WINDOW):
                obs = [d for d in frames[j] if d.row not in erased]
                removed += len(frames[j])-len(obs)
                local[j] = branch.step(j, obs)
                for log in branch.last_events:
                    if log['event'] == 'rejected':
                        rejects[log['reason']] += 1
                    if log['event'] == 'created':
                        new += 1
            if removed != event['gap']:
                raise ValueError('masked rows did not match event')
            score = score_event(event,local,frames,labels,threshold)
            key = {k:event[k] for k in ('seq','start','tid','gap','threshold')}
            controlled.append(dict(**key,method=method,**score,created=new,
                ambiguous=sum(v for k,v in rejects.items() if k.startswith('ambiguous_')),
                rejected=sum(rejects.values())))
        tic = time.perf_counter_ns()
        outputs[f] = tracker.step(f,observations)
        times.append((time.perf_counter_ns()-tic)/1e6)
        for log in tracker.last_events:
            if log['event'] in ('created','reactivated','terminated'):
                counts[log['event']] += 1
            if log['event']=='rejected':
                counts['reject_'+log['reason']] += 1
            if trace is not None and log['event'] != 'candidate':
                trace.write(json.dumps(dict(seq=seq,method=method,**log),separators=(',',':'))+'\n')
    for threshold in by_threshold:
        score = score_original(outputs,frames,labels,threshold)
        original.append(dict(seq=seq,method=method,threshold=threshold,**score,**counts))
    return original,controlled,times
