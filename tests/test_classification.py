"""v1.4 public classification, calibration and streaming compatibility."""
import numpy as np
import pytest

import mushroomnet as mn
from mushroomnet.calibration import _select


@pytest.mark.parametrize("rule", ["binary","count","decay"])
@pytest.mark.parametrize("adaptive", [True,False])
@pytest.mark.parametrize("dtype", [np.float32,np.float64,np.uint8])
def test_single_equals_batch(rule,adaptive,dtype):
    rng = np.random.default_rng(77)
    x = rng.integers(8,size=(67,64)).astype(dtype)[:,::-1]
    y = rng.integers(4,size=len(x))
    model = mn.MushroomBody(64,1024,10,33,4,learning_rule=rule,adaptive_k=adaptive)
    baseline = mn.MushroomBody.from_bytes(model.to_bytes())
    baseline.fit(x,y,group="a")
    assert model.partial_fit(x[:20],y[:20],group="a") is model
    model.partial_fit(x[20:],y[20:],group="a")
    assert model.to_bytes() == baseline.to_bytes()
    frozen = model.to_bytes()
    rows = x.astype(np.float64)
    single = [model.forward(row) for row in rows]
    for threads,simd in ((1,False),(3,True)):
        scores,hits = model._decision_inputs(x,threads,simd)
        np.testing.assert_array_equal(scores,[s.output for s in single])
        np.testing.assert_array_equal(hits,[s.coverage for s in single])
        for policy in (None,mn.RejectionPolicy(.2,.04)):
            assert model.decide_batch(x,policy=policy,threads=threads,simd=simd) == [
                s.decide(policy) for s in single]
    labels = [s.label for s in single]
    assert model.predict_labels(x.reshape(-1,8,8)).tolist() == labels
    assert model.score(x,y) == np.mean([a==b for a,b in zip(labels,y)])
    assert model.score(x,y,reject=False) == (model.predict_batch(rows).argmax(1)==y).mean()
    assert model.to_bytes() == frozen


def test_rejection_and_closed_set():
    m = mn.MushroomBody(4,4,1,1,2,wiring=np.arange(4).reshape(-1,1))
    x = np.eye(4)
    m.partial_fit(x[[0,0,1]],[0,1,0])
    assert m.predict_labels(x).tolist()==[None,0,None,None]
    assert [d.reason for d in m.decide_batch(x)]==["tie","accepted","no_evidence","no_evidence"]
    assert m.predict_labels(x,reject=False).tolist()==[0]*4
    assert m.score(x,[0]*4)==.25 and m.score(x,[0]*4,reject=False)==1.
    assert not m.decide_batch(x[:0])
    assert m.predict_labels(x[:0]).shape==(0,)
    assert m.predict_labels(x[:0],reject=False).shape==(0,)
    with pytest.raises(ValueError):
        m.score(x[:0],[])


@pytest.mark.parametrize("rule",["binary","count","decay"])
def test_calibration_preview_and_snapshot(rule,tmp_path):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(70,16))
    y = rng.integers(3,size=70)
    m = mn.MushroomBody(16,500,4,40,3,learning_rule=rule)
    m.fit(x[:25],y[:25])
    original = m.to_bytes()
    state = m.forward(x[29])
    old = m.policy
    args = dict(x=x[25:45], y=y[25:45],unknown_data=x[45:],target_fpr=.12)
    preview = m.calibrate(**args,apply=False)
    assert m.to_bytes()==original and not preview.applied
    report = m.calibrate(**args)
    assert report.applied and preview.policy == m.policy == report.policy
    assert report.fpr <= .12
    assert report.accuracy == m.score(args["x"],args["y"])
    assert report.rejection_rate == np.mean([d.unknown for d in m.decide_batch(args["x"])])
    assert report.fpr == np.mean([not d.unknown for d in m.decide_batch(args["unknown_data"])])
    assert original[:-20] == m.to_bytes()[:-20]
    assert state.decide()==state.decide(old)
    path = tmp_path/"test.mnet"
    m.save(path)
    restored = mn.load(path)
    assert restored.to_bytes()==m.to_bytes()
    assert restored.decide_batch(x)==m.decide_batch(x)


def test_impossible_target_is_atomic():
    x = np.eye(4)
    m = mn.MushroomBody(4,4,1,1,2,wiring=np.arange(4).reshape(-1,1))
    m.fit(x,[0,1,0,1])
    before = m.to_bytes()
    with pytest.raises(ValueError,match="infeasible"):
        m.calibrate(x,[0,1,0,1],unknown_data=x,target_fpr=0)
    assert m.to_bytes()==before
    assert m.calibrate(x,[0,1,0,1],unknown_data=x,target_fpr=1).fpr==1


def test_untrained_no_evidence_still_abstains():
    m = mn.MushroomBody(4,4,1,1,2)
    x = np.eye(4)
    r = m.calibrate(x,[0,1,0,1],unknown_data=x,target_fpr=0)
    assert r.rejection_rate==1 and r.fpr==r.accuracy==0


def test_exact_search_matches_exhaustive():
    rng = np.random.default_rng(123)
    for _ in range(150):
        f,c = rng.choice([0.,.2,.21,.5,.5+5e-13,1.],size=(2,13))
        kinds = rng.integers(3,size=13)
        n = int((kinds==2).sum())+1
        target = float(rng.choice([0.,.2,.5,1.]))
        opt = []
        for a in [0.,1.,*np.nextafter(f+1e-12,np.inf)]:
            for b in [0.,1.,*np.nextafter(c+1e-12,np.inf)]:
                if a>1 or b>1:
                    continue
                mask = (f+1e-12>=a)&(c+1e-12>=b)
                good,bad,fp = np.bincount(kinds[mask],minlength=3)
                if fp/n <= target:
                    opt.append((-good,bad,fp))
        if opt:
            policy,correct,wrong,false = _select(f,c,kinds,n,target)
            assert (-correct,wrong,false)==min(opt)
            mask = (f+1e-12>=policy.min_familiarity)&(c+1e-12>=policy.min_confidence)
            assert (correct,wrong,false)==tuple(np.bincount(kinds[mask],minlength=3))
        else:
            with pytest.raises(ValueError,match="infeasible"):
                _select(f,c,kinds,n,target)


@pytest.mark.parametrize("changes", [
    dict(target_fpr=-.01),dict(target_fpr=True),dict(target_fpr=float("nan")),
    dict(target_fpr=1.1),dict(apply=1),dict(y=[0,1]),dict(y=[0,1,0,2]),
    dict(unknown_data=np.empty((0,4))),dict(unknown_data=np.eye(5)),
    dict(unknown_data=np.full((2,4),np.nan)),dict(x=np.empty((0,4)),y=[]),
    dict(threads=-1),dict(simd="yes")])
def test_invalid_inputs_leave_memory_unchanged(changes):
    m = mn.MushroomBody(4,4,1,1,2)
    before = m.to_bytes()
    args = dict(x=np.eye(4),y=[0,1,0,1],unknown_data=np.eye(4))
    with pytest.raises((TypeError,ValueError)):
        m.calibrate(**(args|changes))
    assert m.to_bytes()==before


def test_projected_decisions_use_ordered_read():
    m = mn.MushroomBody(4,32,2,4,2,learning_rule="count")
    x = np.eye(4)
    m.fit(x,[0,1,0,1])
    expected = m.decide_batch(x)
    class Projection:
        def candidates(self, body, rows):
            for row in rows:
                yield prior.encode(row)
    prior = mn.MushroomBody.from_bytes(m.to_bytes())
    prior.adaptive_k = False
    m._backend = Projection()
    assert m.decide_batch(x) == expected
