"""Create local-only, self-contained replay from the exact frozen events."""
from context import DATA, ROOT, REPORT, dump, load
from freeze import check
from gaptrack.tracker import Tracker
from gaptrack.data import read_detections
from evaluation.labels import read_labels
from evaluation.protocol import score_event
import json

# seq, tid, deletion start, length, replay start, end, metric crop, title, offline note
CASES = [
    ('0012',1,19,10,11,37,[-5,20,27,52], '十帧后找回旧 ID',
     '开发集 · 第 29 帧重现。E2 新建轨迹，E5 以运动一致性接回 ID 1。'),
    ('0016',1,149,10,142,166,[7,25,15,33], '相邻车辆的歧义',
     '留出集 · 第 158 帧，E5 拒绝把 ID 1 交给邻车候选。159 帧原车回归。两组均恢复。'),
    ('0006',2,38,5,32,51,[-4,16,-2,18], '旧 ID 接到了另一辆车',
     '开发集 · E5 在第 42 帧把 ID 12 交给邻车。第 43 帧原车重现，E2 恢复，E5 误复用。'),
    ('0001',23,89,10,84,105,[-7,25,4,36], '拥挤车列中的两条候选',
     '留出集 · 第 99 帧，E5 排除有竞争的候选，ID 140 关联到原车。E2 同样成功。'),
    ('0019',42,244,10,236,263,[-12,8,27,47], '长缺口后的横向偏移',
     '留出集 · 第 254 帧重现。E5 恢复 ID 187，E2 没有在计分窗口内恢复 ID 219。'),
    ('0012',None,None,0,0,78,[-33,35,0,71], '完整序列 · 79 帧',
     '开发集 · 按作者帧表播放全部帧位。第 78 帧没有输入行，保留预测，不计作检测。'),
]


def plan(b):
    return None if b is None else [round(x,4) for x in (b.x,b.z,b.yaw,b.l,b.w)]


def series(frames,labels,config,low,high,event,modified):
    trackers={m:Tracker(m,config) for m in ('E2','E5')}
    omit=set(event['rows']) if event and modified else set()
    outputs={m:{} for m in trackers}
    result=[]
    for f in range(high+1):
        obs=[d for d in frames[f] if d.row not in omit]
        pack={'frame':f}
        for m,tr in trackers.items():
            out=tr.step(f,obs)
            if f<low:
                continue
            outputs[m][f]=out
            views=[dict(id=v.id,box=plan(v.box),state=v.state,row=v.row,
                        missed=v.missed,predicted=plan(v.predicted)) for v in out]
            pack[m]=dict(views=views,events=tr.last_events,old_id=None)
        if f>=low:
            pack['dets']=[dict(row=d.row,box=plan(d.box)) for d in obs]
            pack['gt']=[dict(id=g.tid,box=plan(g.box)) for g in labels[f] if g.kind=='Car' and g.box]
            result.append(pack)
    verdict={}
    if event:
        for m in trackers:
            verdict[m]=score_event(event,outputs[m],frames,labels,.5)
            for pack in result:
                pack[m]['old_id']=verdict[m]['old_id']
    return result,verdict


def build():
    config,events=check()
    opt=config['tracker']
    cases=[]
    for seq,tid,start,gap,lo,hi,bounds,title,note in CASES:
        event=next((e for e in events[seq]['0.5'] if (e['tid'],e['start'],e['gap'])==(tid,start,gap)),None)
        if start is not None and not event:
            raise ValueError('Case missing from frozen events')
        frames=read_detections(DATA,seq,opt['score_min'])
        labels=read_labels(DATA,seq)
        orig,_=series(frames,labels,opt,lo,hi,event,False)
        controlled,results=series(frames,labels,opt,lo,hi,event,True) if event else ([],{})
        print(seq,lo,hi,results)
        cases.append(dict(title=title,note=note,seq=seq,kind='real',start=start,gap=gap,
                    tid=tid,first=lo,last=hi,bounds=bounds,original=orig,controlled=controlled,results=results))
    expected=[('missed','recovered'),('recovered','recovered'),('recovered','wrong'),
              ('recovered','recovered'),('missed','recovered')]
    for case,pair in zip(cases,expected):
        assert tuple(case['results'][m]['status'] for m in ('E2','E5'))==pair
    assert any(e['reason']=='ambiguous_detection' and e['id']==1
               for f in cases[1]['controlled'] if f['frame']==158 for e in f['E5']['events'])
    data={'cases':cases,'config':opt}
    dump(DATA.parent/'demo_data.json',data)
    template=(ROOT/'tools/player_template.html').read_text(encoding='utf-8')
    assert template.count('__GAPTRACK_DATA__')==1
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    out=ROOT.parent/'GapTrack3D_replay.html'
    out.write_text(template.replace('__GAPTRACK_DATA__',payload),encoding='utf-8')
    print('Wrote',out.name, out.stat().st_size)


if __name__=='__main__':
    build()
