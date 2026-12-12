from dataclasses import replace
from math import pi
from pathlib import Path
import os
import itertools
import json
import numpy as np
import pytest
from gaptrack.geometry import assign, bev_iou, corners, iou3d, intersection
from gaptrack.data import read_detections, read_map, MAP, DET
from gaptrack.tracker import Tracker
from gaptrack.types import Box
from evaluation.labels import read_labels
from evaluation.protocol import score_event
from evaluation.replay import evaluate

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('GAPTRACK_DATA',ROOT.parent.parent/'work'/'GapTrack3D-data'))
B=Box(0,1.5,20,0,4,2,1.5)


def test_axis_convention_and_size():
    np.testing.assert_allclose(corners(B),[[-2,19],[2,19],[2,21],[-2,21]])
    quarter=replace(B,yaw=pi/2)
    np.testing.assert_allclose(corners(quarter),[[-1,22],[-1,18],[1,18],[1,22]])
    assert bev_iou(B,quarter)==pytest.approx(1/3)
    assert iou3d(B,replace(B,y=.75))==pytest.approx(1/3)
    assert iou3d(B,replace(B,y=0))==0.
    assert iou3d(B,replace(B,x=4))==0.
    assert intersection(B,replace(B,yaw=pi))==pytest.approx(8.)


def test_random_rotations_are_symmetric():
    rng=np.random.default_rng(20261212)
    for _ in range(300):
        a=replace(B,yaw=rng.uniform(-pi,pi))
        b=replace(B,x=rng.uniform(-4,4),z=rng.uniform(16,24),yaw=rng.uniform(-pi,pi))
        assert 0<=bev_iou(a,b)<=1
        assert bev_iou(a,b)==pytest.approx(bev_iou(b,a),abs=1e-10)
        assert bev_iou(a,b)==pytest.approx(bev_iou(a,replace(b,yaw=b.yaw+pi)),abs=1e-10)


def test_partial_assignment_against_brute_force():
    rng=np.random.default_rng(42)
    assert assign(np.empty((0,3)))==assign(np.empty((4,0)))==[]
    assert assign(np.full((2,4),np.inf))==[]
    for m,n in [(1,2),(2,1),(3,4),(4,3)]:
        for _ in range(15):
            cost=rng.normal(size=(m,n))
            cost[rng.random(cost.shape)<.4]=np.inf
            pairs=assign(cost)
            val=(-len(pairs),sum(cost[i,j] for i,j in pairs))
            expected=min((-k,sum(cost[i,j] for i,j in zip(rr,cc)))
                for k in range(min(m,n)+1) for rr in itertools.combinations(range(m),k)
                for cc in itertools.permutations(range(n),k)
                if all(np.isfinite(cost[i,j]) for i,j in zip(rr,cc)))
            assert val==pytest.approx(expected)


def write(p,s):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(s,encoding='ascii')


def test_empty_first_interior_and_final_frames_without_labels(tmp_path):
    write(tmp_path/MAP,'0012 empty 000000 000004\n')
    p=tmp_path/DET/'0012.txt'
    line=',2,1,2,3,4,12.4,1.5,2.0,4.0,1,1.7,23,0.15,0.07\n'
    write(p,'1'+line+'3'+line)
    frames=read_detections(tmp_path,'0012')
    assert list(frames)==[0,1,2,3,4]
    assert [len(d) for d in frames.values()]==[0,1,0,1,0]
    assert frames[1][0].box==Box(1,1.7,23,.15,4,2,1.5)
    assert frames[1][0].score==12.4 and frames[3][0].row==2
    write(p,'4'+line.replace('23','NaN'))
    with pytest.raises(ValueError): read_detections(tmp_path,'0012')
    write(p,'5'+line)
    with pytest.raises(ValueError): read_detections(tmp_path,'0012')


@pytest.mark.skipif(not (DATA/MAP).exists(),reason='external KITTI snapshot unavailable')
def test_full_0012_and_isolation(tmp_path):
    cfg=json.loads((ROOT/'configs/selected.json').read_text())['tracker']
    for name in [MAP,DET+'/0012.txt']:
        write(tmp_path/name,(DATA/name).read_text())
    assert not (tmp_path/'scripts/KITTI/label').exists()
    stream=read_detections(tmp_path,'0012',cfg['score_min'])
    assert sum(map(len,read_map(DATA).values()))==3919
    assert len(stream)==79 and stream[78]==[] and stream[0] and stream[77]
    assert sum(map(len,read_detections(tmp_path,'0012',-float('inf')).values()))==248
    tr=Tracker('E5',cfg)
    output=[tr.step(f,d) for f,d in stream.items()]
    assert not any(v.row for v in output[-1])
    tr.reset()
    assert tr.step(0,stream[0])==output[0]


@pytest.mark.skipif(not (DATA/'scripts/KITTI/label/0012.txt').exists(),reason='requires sample labels')
def test_branch_identical_to_separate_replay():
    cfg=json.loads((ROOT/'configs/selected.json').read_text())['tracker']
    evt=json.loads((ROOT/'reports/interventions.json').read_text())['0012']['0.5']
    event=next(e for e in evt if e['tid']==1 and e['start']==19 and e['gap']==10)
    frames,gt=read_detections(DATA,'0012'),read_labels(DATA,'0012')
    assert sum(map(len,gt.values()))==354
    for method,verdict in [('E2','missed'),('E5','recovered')]:
        original,controlled,_=evaluate('0012',method,cfg,frames,gt,{.5:[event]})
        tracker=Tracker(method,cfg)
        outputs={f:tracker.step(f,[d for d in v if d.row not in event['rows']]) for f,v in frames.items()}
        separate=score_event(event,outputs,frames,gt,.5)
        assert controlled[0]['status']==separate['status']==verdict
        assert all(controlled[0][k]==v for k,v in separate.items())
        assert original==evaluate('0012',method,cfg,frames,gt,{.5:[]})[0]
