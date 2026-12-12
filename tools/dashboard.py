"""Compile aggregate CSVs into an offline interactive experiment report."""
import csv
import json
from context import ROOT, REPORT, load
from summarize import verify_lock


def rows(name,fields,all_only=False):
    with (REPORT/name).open(encoding='utf-8-sig',newline='') as f:
        return [[row[k] for k in fields.split()] for row in csv.DictReader(f)
                if not all_only or row['seq']=='ALL']


if __name__=='__main__':
    config,run=verify_lock()
    payload={
        'summary':rows('summary.csv','split threshold subset method gap n recovered wrong missed unbuilt uncertain built wait_mean',True),
        'paired':rows('paired.csv','split threshold subset comparison gap seq n e5_recovered base_recovered wins losses ties'),
        'raw':rows('original_summary.csv','split threshold method tp fp fn idsw frag recall',True),
        'speed':rows('latency_summary.csv','split method frames mean_detections p50_ms p95_ms',True),
        'time':run['wall_seconds'],'peak':round(run['peak_wset_bytes']/2**20,1) if run['peak_wset_bytes'] else 'N/A'
    }
    path=ROOT.parent/'GapTrack3D_results.html'
    template=(ROOT/'tools/dashboard_template.html').read_text(encoding='utf-8')
    data=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    path.write_text(template.replace('__RESULTS__',data),encoding='utf-8')
    print('Wrote',path.name,path.stat().st_size)
