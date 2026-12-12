"""Development only. Locks the selected settings into a separate artifact."""
from context import CFG, DATA, REPORT, ROOT, csv_write, dump
from evaluation.labels import read_labels
from evaluation.protocol import prepare
from evaluation.replay import evaluate
from gaptrack.data import read_detections
from data_check import verify
from itertools import product


def tune():
    verify()
    series = []
    for seq in CFG['dev']:
        frames = read_detections(DATA,seq,CFG['tracker']['score_min'])
        gt = read_labels(DATA,seq)
        events,_ = prepare(seq,frames,gt,.5,CFG['seed'],CFG['cap'])
        series.append((seq,frames,gt,{.5: events}))
    records = []
    for maha,margin in product((5.99,9.21),(.3,.7)):
        opt = dict(CFG['tracker'],maha_max=maha,ambiguity=margin)
        details=[]
        for seq,frames,gt,manifests in series:
            _,scored,_ = evaluate(seq,'E5',opt,frames,gt,manifests)
            details.extend(scored)
        row = dict(maha_max=maha,ambiguity=margin)
        for k,group in [('g5',[a for a in details if a['gap']==CFG['primary_gap']]),('all',details)]:
            n_ok = sum(d['status']=='recovered' for d in group)
            n_bad = sum(d['status']=='wrong' for d in group)
            row[k+'_n'],row[k+'_ok'],row[k+'_bad'] = len(group),n_ok,n_bad
            row[k+'_utility'] = n_ok-3*n_bad
        print(row,flush=True)
        records.append(row)
    best = max(records,key=lambda r:(r['g5_utility'],r['all_utility'],-r['maha_max'],r['ambiguity']))
    csv_write(REPORT/'tuning.csv',records)
    chosen = dict(CFG['tracker'],**{k:best[k] for k in ('maha_max','ambiguity')})
    dump(ROOT/'configs/selected.json',dict(CFG,tracker=chosen))
    print('Selected',chosen,flush=True)


if __name__ == '__main__':
    tune()
