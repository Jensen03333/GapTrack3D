"""Prepare interventions from original detections only, before any held-out run."""
from context import ROOT, REPORT, DATA, load, dump, sha, csv_write
from data_check import verify
from gaptrack.data import read_detections
from evaluation.labels import read_labels
from evaluation.protocol import prepare, GAPS, WINDOW

LOCK=ROOT/'configs/frozen.json'
EVENTS=REPORT/'interventions.json'


def freeze():
    verify()
    config=load(ROOT/'configs/selected.json')
    assert config['gaps']==list(GAPS) and config['window']==WINDOW
    assert not set(config['dev']).intersection(config['holdout'])
    events, counts = {}, []
    for split in ('dev','holdout'):
        for seq in config[split]:
            frames=read_detections(DATA,seq,config['tracker']['score_min'])
            labels=read_labels(DATA,seq)
            events[seq]={}
            for t in config['thresholds']:
                items, out = prepare(seq, frames, labels, t, config['seed'], config['cap'])
                for gap, row in out.items():
                    assert row['eligible']==row['selected']+row['unsampled']
                    assert row['anchors']==sum(v for k,v in row.items() if k not in ('anchors','selected','unsampled'))
                    counts.append(dict(split=split,seq=seq,threshold=t,gap=int(gap),**row))
                events[seq][str(t)]=items
                assert len(items)==sum(x['selected'] for x in out.values())
                assert all(len(set(e['rows']))==e['gap'] for e in items)
    dump(EVENTS,events)
    csv_write(REPORT/'exclusions.csv',counts)
    files = (sorted((ROOT/'src/gaptrack').glob('*.py'))+sorted((ROOT/'evaluation').glob('*.py'))
             +[ROOT/'configs'/n for n in ('experiment.json','selected.json','sources.json')]
             +[REPORT/n for n in ('DESIGN.md','SELECTION.md','tuning.csv','exclusions.csv')]
             +[ROOT/'tools'/n for n in ('context.py','freeze.py','tune.py','experiment.py')]+[EVENTS])
    lock = dict(protocol='GapTrack3D-v1', SHA256={f.relative_to(ROOT).as_posix():sha(f) for f in files})
    if LOCK.exists() and load(LOCK)!=lock:
        raise RuntimeError('changed experiment: compare and explicitly archive the old lock before freezing again')
    dump(LOCK,lock)
    print('Frozen', sha(LOCK),len(files),'files')
    for part in ('dev','holdout'):
        for t in config['thresholds']:
            print(part,t,sum(len(events[s][str(t)]) for s in config[part]))


def check():
    verify()
    changed = [path for path,h in load(LOCK)['SHA256'].items() if sha(ROOT/path)!=h]
    if changed:
        raise RuntimeError(f'changed after freeze: {changed}')
    return load(ROOT/'configs/selected.json'), load(EVENTS)


if __name__=='__main__':
    freeze()
