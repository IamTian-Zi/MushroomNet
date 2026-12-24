"""Local landmarks must be causal, bounded and compatible with older files."""
import json
import struct
import zlib

import numpy as np
import pytest

import mushroomnet as mn
from mushroomnet.local import _Encoder, _Landmarks, _support
from mushroomnet.stream import DualMemory, FrameProcessor, LocalPolicy, TemporalPolicy, VideoStream


def memory(local=None, **kw):
    short = mn.MushroomBody(learning_rule="decay", decay_mode="time", decay=.5**.25)
    return DualMemory(short, local=local or LocalPolicy(), **kw)


def frames():
    return np.random.default_rng(46).integers(256, size=(3,216,384,3), dtype=np.uint8)


def teach(m, frame, y=0, group="a"):
    p = FrameProcessor(m)
    for t in (0, 2):
        result = p.process(frame,label=y,group=group,timestamp_ns=t*10**9)
    return result


@pytest.mark.parametrize("kwargs", (dict(min_inliers=3),dict(min_margin=0),
                         dict(max_points=2049),dict(max_points=6),dict(max_points=True)))
def test_policy(kwargs):
    with pytest.raises((ValueError,TypeError)):
        LocalPolicy(**kwargs)


def test_local_checkpoint_without_opencv():
    m = memory()
    assert m.to_bytes().startswith(b"MND3")
    assert DualMemory.from_bytes(m.to_bytes()).to_bytes() == m.to_bytes()
    assert DualMemory(m.short).to_bytes().startswith(b"MND1")
    assert DualMemory(m.short,min_projection=.9).to_bytes().startswith(b"MND2")
    with pytest.raises(TypeError):
        DualMemory(m.short,local=True)


def test_geometry():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(40)
    xy = rng.uniform([20,20],[310,165],size=(20,2)).astype(np.float32)
    desc = rng.integers(256,size=(20,32),dtype=np.uint8)
    a = _Landmarks(xy,desc)
    b = _Landmarks(xy+[12.,8.],desc)
    assert _support(a,b) == 20
    assert _support(a,_Landmarks(xy*.01+5,desc)) == 0
    assert _support(a,_Landmarks(xy,np.zeros_like(desc))) == 0
    assert _support(a,_Landmarks.unpack(b"",LocalPolicy())) == 0


@pytest.mark.parametrize("projection", [None,.975])
def test_local_checkpoint_occlusion_and_decay(projection,tmp_path):
    pytest.importorskip("cv2")
    m = memory(min_projection=projection)
    a = frames()[0]
    result = teach(m,a)
    assert result.memory_event == "promoted" and not result.local_scores.any()
    masked = a.copy()
    masked[:,120:260] = 0
    path = tmp_path/"test.mnd"
    m.save(path)
    restored = DualMemory.load(path)
    assert m.to_bytes() == restored.to_bytes()
    for model in (m,restored):
        p = FrameProcessor(model)
        r = p.process(masked,timestamp_ns=0)
        assert r.local_scores[0] >= 8 and r.decision.label == 0
        assert p.process(a*0,timestamp_ns=1).decision.unknown
        assert model.stats()["confirmed"] == 1
        model.advance_decay(seconds=1200)
        assert p.process(a,timestamp_ns=2).decision.unknown
        model.forget("a")
        assert not model._landmarks
        assert p.process(a,timestamp_ns=3).decision.unknown
    assert m.to_bytes() == restored.to_bytes()


def test_local_conflict_and_eviction():
    pytest.importorskip("cv2")
    m = memory(capacity=1)
    a,b,_ = frames()
    teach(m,a)
    assert teach(m,a).memory_event == "refreshed"
    assert len(m._landmarks) == 1
    p = FrameProcessor(m)
    p.process(a,label=1,timestamp_ns=0)
    opposite = mn.RejectionPolicy()._evaluate(np.array([0.,1.]),np.array([0.,1.]))
    query = _Encoder(m.local)(a)
    assert m._local_read(opposite,query)[1].reason == "local_conflict"
    teach(m,b,1,"b")
    assert len(m._landmarks) == 1
    assert FrameProcessor(m).process(a).local_scores[0] == 0
    m.clear_memory()
    assert not m._landmarks


def test_corrupt_local_checkpoint():
    pytest.importorskip("cv2")
    m = memory()
    teach(m,frames()[0])
    raw = m.to_bytes()
    end = 12+struct.unpack_from("<Q",raw,4)[0]
    info = json.loads(raw[end:-4])
    for invalid in ([], ["AA=="], ["*"]):
        info["landmarks"] = invalid
        data = raw[:end]+json.dumps(info).encode()
        with pytest.raises(ValueError):
            DualMemory.from_bytes(data+struct.pack("<I",zlib.crc32(data)))


@pytest.mark.parametrize("policy",[LocalPolicy(),LocalPolicy(on_demand=True,multiview=True)])
def test_video_and_push_local_same(monkeypatch,policy):
    pytest.importorskip("cv2")
    import mushroomnet.stream as stream
    t = [0]
    monkeypatch.setattr(stream,"perf_counter_ns",lambda:t[0])
    monkeypatch.setattr(stream,"sleep",lambda dt:t.__setitem__(0,t[0]+round(dt*1e9)))
    a,b = memory(policy), memory(policy)
    frame = frames()[0]
    seq = [frame]*6+[frame*0,frame]
    labels = [0,None,0,None,None,None,None,None]
    opts = dict(temporal=TemporalPolicy(2,max_misses=2))
    p = FrameProcessor(a,**opts)
    with VideoStream(b,seq,fps=2,latest=False,labels=labels,**opts) as v:
        for r in v:
            ref = p.process(seq[r.index],timestamp_ns=r.index*500_000_000,label=labels[r.index])
            assert r.decision == ref.decision
            assert r.local_reason == ref.local_reason
            np.testing.assert_array_equal(ref.local_scores,r.local_scores)
    assert a.to_bytes()==b.to_bytes()
    with pytest.raises(ValueError):
        p.process(np.ones(750),timestamp_ns=5_000_000_000)


@pytest.mark.parametrize("kw",[{"on_demand":1},{"multiview":"true"},{"retry_frames":-1},
                                {"min_global_confidence":float("nan")}])
def test_demand_policy_checks(kw):
    with pytest.raises((TypeError,ValueError)):
        LocalPolicy(**kw)


def test_demand_conflict_change_and_timeout():
    from mushroomnet.local import _Demand
    from mushroomnet.decision import Decision
    gate = _Demand(LocalPolicy(on_demand=True,retry_frames=1))
    x = np.ones(4)
    miss = Decision(None,"novel",1.,0.,0.)
    accept = Decision(0,"accepted",.1,0.,.9)
    assert gate.reason(accept,x,0) == "global"
    assert gate.reason(Decision(0,"accepted",.8,0.,.2),x,0) == "matched"
    assert gate.reason(Decision(None,"layer_conflict",.1,1.,0.),x,0) == "conflict"
    gate.observe(miss,np.zeros(2),x,0)
    assert gate.reason(miss,x,1)=="stable_miss"
    assert gate.reason(miss,x,2)=="matched"
    gate.observe(miss,np.zeros(2),x,2)
    assert gate.reason(miss,x*2,3)=="matched"
    gate.observe(miss,np.zeros(2),x,3)
    assert gate.reason(miss,x,160_000_000)=="matched"
    gate.observe(miss,np.array([4.,0.]),x,160_000_000)
    assert gate.reason(miss,x,160_000_001)=="matched"


def test_demand_skips_encoding_and_never_copies_output():
    pytest.importorskip("cv2")
    x = frames()[0]
    m = memory(LocalPolicy(on_demand=True,retry_frames=3))
    teach(m,x)
    p = FrameProcessor(m)
    encoder = p._local_encoder
    calls = []
    def count(image):
        calls.append(1)
        return encoder(image)
    p._local_encoder=count
    r = p.process(x,timestamp_ns=0)
    assert r.local_reason=="global" and r.local_scores is None and r.decision.label==0
    assert not calls
    for i in range(5):
        r=p.process(x*0,timestamp_ns=(i+1)*10_000_000)
        assert r.decision.unknown
        assert r.local_reason==("matched" if i in (0,4) else "stable_miss")
    assert len(calls)==2
    p.reset_history()
    assert p.process(x*0,timestamp_ns=60_000_000).local_reason=="matched"
    assert len(calls)==3


def test_multiview_only_changes_confirmed_templates():
    pytest.importorskip("cv2")
    frame=frames()[0]
    opts=LocalPolicy(on_demand=True,multiview=True)
    a,b=memory(),memory(opts)
    for m in (a,b):
        teach(m,frame)
    assert a.short.to_bytes()==b.short.to_bytes()
    assert a._confirmed.rows==b._confirmed.rows
    x,y=a._landmarks[0],b._landmarks[0]
    assert len(x.xy)<len(y.xy)<=2*opts.max_points
    np.testing.assert_array_equal(y.xy[:len(x.xy)],x.xy)
    np.testing.assert_array_equal(y.descriptors[:len(x.xy)],x.descriptors)
    clone=DualMemory.from_bytes(b.to_bytes())
    assert clone.to_bytes()==b.to_bytes() and clone.local==opts
    p=FrameProcessor(clone)
    before=clone.to_bytes()
    p.process(frame,timestamp_ns=0)
    assert clone.to_bytes()==before
    clone.forget("a")
    assert not clone._landmarks


def test_multiview_does_not_replay_unconfirmed_or_filtered_inputs():
    pytest.importorskip("cv2")
    from mushroomnet.stream import KeyframePolicy
    p=FrameProcessor(memory(LocalPolicy(multiview=True)),keyframes=KeyframePolicy())
    x=frames()[0]
    def fail(*args):
        pytest.fail("no confirmed teaching event")
    p._local_encoder.reinforce=fail
    assert p.process(x,label=0,timestamp_ns=0).memory_event=="candidate"
    assert p.process(x,label=0,timestamp_ns=2*10**9).write_reason=="similar"
    result = p.process(x,timestamp_ns=3*10**9)
    assert result.memory_event is None and not result.local_scores.any()
    assert p.model.stats()['confirmed'] == 0


def test_secondary_support_does_not_overrule_strong_originals(monkeypatch):
    pytest.importorskip("cv2")
    from mushroomnet import dual
    from mushroomnet.decision import Decision
    model=memory(LocalPolicy(multiview=True))
    teach(model,frames()[0])
    query=model._originals[0]
    unknown=Decision(None,"novel",1,0,0)
    calls=[]
    first=10
    def support(q, template):
        calls.append(template)
        return first if template is query else 15
    monkeypatch.setattr(dual,"_support",support)
    scores, result=model._local_read(unknown,query)
    assert scores[0]==10 and len(calls)==1 and result.label==0
    first=5
    scores, result=model._local_read(unknown,query)
    assert scores[0]==15 and len(calls)==3 and result.label==0
    first=0
    assert model._local_read(unknown,query)[1].unknown and len(calls)==4


def test_original_count_validation():
    pytest.importorskip("cv2")
    model=memory(LocalPolicy(multiview=True))
    teach(model,frames()[0])
    raw=model.to_bytes()
    end=12+struct.unpack_from("<Q",raw,4)[0]
    meta=json.loads(raw[end:-4])
    for bad in ([],[True],[-1],[9999]):
        meta["original_counts"]=bad
        data=raw[:end]+json.dumps(meta).encode()
        with pytest.raises(ValueError):
            DualMemory.from_bytes(data+struct.pack("<I",zlib.crc32(data)))



@pytest.mark.parametrize("options", [dict(views_per_label=True),dict(views_per_label=65),
                                  dict(match_overlap=1)])
def test_real_view_options(options):
    with pytest.raises((TypeError, ValueError)):
        LocalPolicy(**options)


def test_view_lifetime_and_checkpoint():
    pytest.importorskip("cv2")
    a,b,c = frames()
    model = memory(LocalPolicy(views_per_label=2,match_overlap=True))
    before = model.short.to_bytes()
    for name,image in (("a",a),("b",b),("a",a),("c",c)):
        assert model.teach_view(image,0,view_id=name,group="route")
    assert model.teach_view(b,1,view_id="a",group="other")
    assert not model.teach_view(a*0,0,view_id="bad",group="route")
    assert model.view_count==3 and model.short.to_bytes()==before
    raw = model.to_bytes()
    model = DualMemory.from_bytes(raw)
    assert raw == model.to_bytes()
    p = FrameProcessor(model)
    assert [p.process(x,timestamp_ns=i).instant.label for i,x in enumerate((a,b,c))]==[0,1,0]
    model.forget("route")
    assert model.view_count==1
    assert FrameProcessor(model).process(a).instant.unknown
    model.advance_decay(seconds=1200)
    assert FrameProcessor(model).process(b).instant.unknown
    model.clear_memory()
    assert model.view_count==0
    with pytest.raises(ValueError):
        memory().teach_view(a,0,view_id="a")
    with pytest.raises(ValueError):
        model.teach_view(a,model.short.output_dim,view_id="a")
    with pytest.raises(ValueError):
        model.teach_view(a,0,view_id=" ")


def test_view_ties_and_malformed_checkpoint():
    pytest.importorskip("cv2")
    a = frames()[0]
    m = memory(LocalPolicy(views_per_label=1,match_overlap=True))
    for label in (0,1):
        m.teach_view(a,label,view_id="A")
    assert FrameProcessor(m).process(a).instant.unknown
    raw = m.to_bytes()
    end = 12+struct.unpack_from("<Q",raw,4)[0]
    meta = json.loads(raw[end:-4])
    x = meta["views"][0]
    for bad in ([x,x], [x,[0,None,"B",0,x[-1]]], [[0,None,"x",-1,x[-1]]],
                [[0,None,"x",0,""]], [x[:-1]], [None]):
        meta["views"] = bad
        data = raw[:end]+json.dumps(meta).encode()
        with pytest.raises(ValueError):
            DualMemory.from_bytes(data+struct.pack("<I",zlib.crc32(data)))


def test_shared_footprint_affine_and_degenerate():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(12)
    xy = rng.uniform((20,20),(240,160),(25,2)).astype(np.float32)
    d = rng.integers(256,size=(len(xy),32),dtype=np.uint8)
    a = _Landmarks(xy,d)
    b = _Landmarks(xy @ np.array([[1.1,.1],[.2,.8]],np.float32)+[50,12],d)
    plain, partial = _support(a,b,overlap=True)
    assert partial >= 24 and plain < partial
    for bad in (xy*[-1,1]+[300,0], xy+[380,0], xy*[1,0]):
        assert _support(a,_Landmarks(bad,d),overlap=True)[1]==0
    assert _support(a,_Landmarks(xy[:2],d[:2]),overlap=True)==(0,0)
