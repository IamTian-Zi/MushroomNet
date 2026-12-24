"""The long bank is label-gated. Temporal decisions must be online and causal."""
import json
import struct
import zlib

import numpy as np
import pytest

import mushroomnet as mn
from mushroomnet.stream import DualMemory, FrameProcessor, KeyframePolicy, TemporalPolicy, VideoStream

X = np.eye(4)


def short():
    return mn.MushroomBody(4, 4, 1, 1, 2, wiring=np.arange(4)[:,None],
                           learning_rule="decay", decay=.25, decay_mode="time",
                           policy=mn.RejectionPolicy(.6,.5))


def feed(m, **opts):
    return FrameProcessor(m, transform=lambda x:x, **opts)


def test_two_visits_and_delayed_recall():
    m = DualMemory(short(),half_life_s=8)
    p = feed(m)
    first = p.process(X[0],label=0,timestamp_ns=0)
    assert first.memory_event == "candidate" and first.decision.unknown
    assert p.process(X[0],label=0,timestamp_ns=10).memory_event == "waiting"
    r = p.process(X[0],timestamp_ns=2_000_000_000)
    assert r.memory_event is None and r.decision.unknown
    r = p.process(X[0],label=0,timestamp_ns=3_000_000_000)
    assert r.memory_event == "promoted" and not r.long_scores.any()
    assert m.stats()["confirmed"] == 1
    r = p.process(X[0],timestamp_ns=11_000_000_000)
    assert r.state.unknown and r.decision.label == 0
    np.testing.assert_array_equal(r.long_scores,[.5,0])
    assert p.process(X[0],timestamp_ns=19_000_000_000).decision.unknown
    assert p.process(X[0],label=0,timestamp_ns=19_000_000_000).memory_event == "refreshed"
    assert not first.long_scores.any() and first.state.unknown


def test_timeouts_capacity_label_and_group():
    m = DualMemory(short(),capacity=2,confirm_within_s=2)
    p = feed(m)
    def learn(t,i=0,label=0,g="a"):
        return p.process(X[i],label=label,group=g,timestamp_ns=t*10**9).memory_event
    assert learn(0) == learn(3) == learn(4,g="b") == learn(5,label=1) == "candidate"
    assert m.stats()["pending"] == 2
    assert learn(6,g="b") == "promoted"
    assert learn(7,label=1) == "promoted"
    assert learn(8,1) == "candidate"
    assert learn(9,1) == "promoted"
    assert m.stats()["confirmed"] == 2
    assert not p.process(X[0],timestamp_ns=10**10).long_scores[0]
    m.forget("a")
    assert m.stats()["confirmed"] == 0
    m.clear_memory()
    assert m.stats()["short"]["samples_seen"] == m.stats()["pending"] == 0


def test_conflict_abstains_instead_of_copying_long_label():
    m = DualMemory(short())
    p = feed(m)
    for t in (0,1):
        p.process(X[0],label=0,timestamp_ns=t*10**9)
    p.process(X[0],label=1,timestamp_ns=5*10**9)
    r = p.process(X[0],timestamp_ns=5*10**9)
    assert r.state.label == 1 and r.long_scores[0] > .9
    assert r.decision.reason == "layer_conflict" and r.decision.unknown


def test_skips_and_duplicates_do_not_confirm():
    m = DualMemory(short())
    p = feed(m,keyframes=KeyframePolicy(),max_fps=2)
    p.process(X[0],label=0,timestamp_ns=0)
    assert p.process(X[0],label=0,timestamp_ns=100) is None
    r = p.process(X[0],label=0,timestamp_ns=3*10**9)
    assert r.write_reason == "similar" and r.memory_event is None
    assert not m.stats()["confirmed"]


def test_temporal_abstention_and_gap():
    m = mn.MushroomBody(4,4,1,1,2,wiring=np.arange(4)[:,None])
    m.fit(X[:2],[0,1])
    p = feed(m,temporal=TemporalPolicy(confirmations=2,max_gap_s=.1))
    def decide(i,ms):
        return p.process(X[i],timestamp_ns=ms*10**6).decision
    assert decide(0,0).reason == "pending"
    assert decide(0,0).unknown
    assert decide(0,10).label == 0
    assert decide(1,20).unknown
    assert decide(2,30).reason == "no_evidence"
    assert decide(1,40).unknown and decide(1,50).label == 1
    assert decide(1,200).unknown
    p.reset_history()
    assert decide(1,201).unknown


def test_both_layers_checkpoint_and_continuation(tmp_path):
    m = DualMemory(short(),capacity=8,confirm_after_s=.25,confirm_within_s=2,
                   overlap=.8,half_life_s=40,policy=mn.RejectionPolicy(.5,.3))
    p = feed(m)
    for t,i in enumerate([0,0,1]):
        p.process(X[i],label=i,group="test",timestamp_ns=t*10**9)
    path = tmp_path/"dual.mnd"
    m.save(path)
    clone = DualMemory.load(path)
    assert clone.to_bytes() == m.to_bytes()
    for model in (m,clone):
        model.advance_decay(seconds=1)
        q = feed(model)
        assert q.process(X[1],label=1,group="test",timestamp_ns=0).memory_event=="promoted"
        assert q.process(X[0],timestamp_ns=10**9).decision.label==0
    assert clone.to_bytes() == m.to_bytes()
    for bad in [b"",m.to_bytes()[:-1],m.short.to_bytes()]:
        with pytest.raises(ValueError):
            DualMemory.from_bytes(bad)


def test_corrupt_pattern():
    m = DualMemory(short())
    feed(m).process(X[0],label=0)
    data = m.to_bytes()
    end = 12+struct.unpack_from("<Q",data,4)[0]
    info = json.loads(data[end:-4])
    info["pending"][0][3] = [99]
    data = data[:end]+json.dumps(info).encode()
    with pytest.raises(ValueError):
        DualMemory.from_bytes(data+struct.pack("<I",zlib.crc32(data)))


@pytest.mark.parametrize("projection", [None, .975])
def test_stream_and_push_equal(monkeypatch, projection):
    import mushroomnet.stream as stream
    # Synchronous playback uses scheduled source time. Avoid wall-clock sleeps.
    t = [0]
    monkeypatch.setattr(stream,"perf_counter_ns",lambda:t[0])
    monkeypatch.setattr(stream,"sleep",lambda dt:t.__setitem__(0,t[0]+round(dt*1e9)))
    a,b = (DualMemory(short(),confirm_after_s=.1,min_projection=projection) for _ in range(2))
    frames = np.repeat(X[:2],6,axis=0)
    labels = [0]*3+[None]*3+[1]*3+[None]*3
    opts = dict(transform=lambda x:x, temporal=TemporalPolicy(2, max_misses=2))
    q = FrameProcessor(a,**opts)
    with VideoStream(b,frames,latest=False,fps=10,labels=labels,**opts) as s:
        for r in s:
            ref = q.process(frames[r.index],timestamp_ns=r.index*10**8,label=labels[r.index])
            assert r.decision == ref.decision and r.instant == ref.instant
            assert r.projection == ref.projection
            np.testing.assert_array_equal(ref.long_scores,r.long_scores)
            np.testing.assert_array_equal(ref.state.output,r.state.output)
    assert s.processed == 12 and a.to_bytes()==b.to_bytes()


@pytest.mark.parametrize("kwargs",[{"half_life_s":.1},{"overlap":0},{"capacity":0},
                                    {"confirm_after_s":61},{"confirm_after_s":float("nan")}])
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        DualMemory(short(),**kwargs)


def test_invalid_mode():
    with pytest.raises(ValueError):
        DualMemory(mn.MushroomBody())
    with pytest.raises(ValueError):
        TemporalPolicy(0)
    with pytest.raises(ValueError):
        TemporalPolicy(max_gap_s=0)


def test_projected_verification_checkpoint_and_forget():
    m = DualMemory(short(), min_projection=.95)
    p = feed(m)
    for t in (0, 1):
        for i in (0, 1):
            p.process(X[i], label=0, group=str(i), timestamp_ns=t*10**9)
    # Same winning KC, a formerly unseen feature outside the learned span.
    probe = X[0]+.8*X[2]
    for model in (m, DualMemory.from_bytes(m.to_bytes())):
        assert model.to_bytes()[:4] == b"MND2" and model.min_projection == .95
        q = feed(model)
        a = q.process(X[0]+.8*X[1], timestamp_ns=0)
        assert a.projection == pytest.approx(1) and a.decision.label == 0
        b = q.process(probe, timestamp_ns=1)
        assert b.state.label == 0 and b.decision.reason == "unverified"
        assert b.projection == pytest.approx(1/np.sqrt(1.64))
        model.forget("1")
        assert q.process(X[0]+.8*X[1], timestamp_ns=2).decision.unknown
        model.clear_memory()
        assert q.process(X[0], timestamp_ns=3).projection is None
    assert m.to_bytes() == model.to_bytes()


def test_refresh_evict_and_zero_projection():
    m = DualMemory(short(), capacity=1, min_projection=.99)
    p = feed(m)
    def push(x, t, label=None):
        return p.process(x, timestamp_ns=t*10**9, label=label)
    push(X[0], 0, 0)
    assert push(X[0], 0).instant.reason == "unverified"
    assert push(X[0], 1, 0).instant.unknown
    assert push(X[0], 1).decision.label == 0
    assert push(X[0]+.8*X[1], 2, 0).memory_event == "refreshed"
    assert push(X[0], 2).decision.unknown
    push(X[2], 3, 0)
    push(X[2], 4, 0)
    assert push(X[2], 4).decision.label == 0
    assert push(X[0]+.8*X[1], 4).decision.unknown
    assert push(X[0]*0, 4).decision.unknown
    assert len(m._space.vectors) == 1
    assert m.to_bytes() == DualMemory.from_bytes(m.to_bytes()).to_bytes()


def test_tolerate_short_dropouts_only_after_confirmation():
    m = mn.MushroomBody(4,4,1,1,2,wiring=np.arange(4)[:,None])
    m.fit(X[:2], [0,1])
    p = feed(m, temporal=TemporalPolicy(2, .1, max_misses=2))
    def output(i, t):
        return p.process(X[i], timestamp_ns=t*10**6).decision.label
    seq = [0,2,0,0,2,2,0,1,1,2,2,2,1,1]
    assert [output(x,t) for t,x in enumerate(seq)] == [
        None,None,None,0,None,None,0,None,1,None,None,None,None,1]
    assert output(2, 90) is None
    assert output(1, 120) is None  # gap measured from the last accepted frame
    assert output(1, 130) == 1
    p.reset_history()
    assert output(1, 140) is None


def test_projection_archive_shape_and_policy_validation():
    for value in (0, 1.1, True, float("nan")):
        with pytest.raises(ValueError):
            DualMemory(short(), min_projection=value)
    with pytest.raises(ValueError):
        TemporalPolicy(max_misses=-1)
    m = DualMemory(short(), min_projection=.9)
    p = feed(m)
    for t in (0,1):
        p.process(X[0], label=0, timestamp_ns=t*10**9)
    data = m.to_bytes()
    end = 12+struct.unpack_from("<Q",data,4)[0]
    info = json.loads(data[end:-4])
    for invalid in ([], ["AA=="], ["!"]):
        info["vectors"] = invalid
        raw = data[:end]+json.dumps(info).encode()
        with pytest.raises(ValueError):
            DualMemory.from_bytes(raw+struct.pack("<I",zlib.crc32(raw)))
