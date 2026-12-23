import json
import math

import numpy as np
import pytest

from experiments import capacity as exp
from experiments import capacity_summary as report
import mushroomnet as mn


CFG = json.loads(exp.CONFIG.read_text(encoding="utf-8"))


def test_matched_grid_and_nested_top_k():
    keys = list(exp.grid(CFG))
    assert len(keys) == len(set(keys)) == 24
    for n in CFG["sizes"]:
        for seed in CFG["seeds"]:
            assert (n, 50, seed) in keys
            assert (n, n//100, seed) in keys
            assert (n, n//500, seed) in keys
    x = exp.at_start(1, 1)
    small = mn.MushroomBody(top_k=10)
    normal = mn.MushroomBody()
    np.testing.assert_array_equal(small.encode(x), normal.encode(x)[:10])
    np.testing.assert_array_equal(normal.wiring, mn.MushroomBody(kc_dim=6000).wiring[:5000])


def test_capacity_is_deterministic_and_read_only_between_writes():
    cfg = dict(CFG, checkpoints=[1, 10, 25, 50], novel_vectors=8)
    body = mn.MushroomBody(kc_dim=100, top_k=10, adaptive_k=False)
    curve = exp.capacity(body, cfg)
    assert body.stats()["samples_seen"] == 50
    assert body.stats()["saturation"][1] == 0
    assert curve[0]["saturation"] == .1
    assert curve[1]["independent"] == pytest.approx(1 - .9**10)
    assert np.all(np.diff([r["novel"] for r in curve], axis=0) >= 0)
    body.clear_memory()
    assert exp.capacity(body, cfg) == curve


@pytest.mark.parametrize("condition", exp.CONDITIONS)
def test_observations_match_first_navigation_frame(condition):
    x = exp.at_start(1, 1, **exp.observation(CFG, condition, 1, 1))
    assert x.shape == (750,) and x.dtype == np.float32
    if condition == "clean":
        np.testing.assert_array_equal(x, exp.camera(3, 0, math.pi/2))
    else:
        assert not np.array_equal(x, exp.at_start(1, 1))

    class Stop(Exception):
        pass

    class Probe:
        def predict(self, observed):
            np.testing.assert_array_equal(observed, x)
            raise Stop

    with pytest.raises(Stop):
        exp.home(Probe(), 1, 1, trained=True, **exp.observation(CFG, condition, 1, 1))


def test_count_imbalance_matches_rescaled_evidence():
    model = mn.MushroomBody(learning_rule="count", kc_dim=500, top_k=10, adaptive_k=False)
    data = exp.interference(model, CFG)
    assert len(data["pairs"]) == 24
    for pair in data["pairs"]:
        c = pair["common"]
        assert pair["wrong_share"] == pytest.approx(4*c / (10 + 4*c))
    rows = data["natural"]
    for base, left, right in zip(rows[:24], rows[24:48], rows[48:], strict=True):
        assert report.pose(base) == report.pose(left) == report.pose(right)
        assert left["left"] == 4*base["left"] and left["right"] == base["right"]
        assert right["right"] == 4*base["right"] and right["left"] == base["left"]
    assert not report.correct(dict(tangent=-1, left=0, right=0))


def test_aggregate_counts_trials_and_uses_peak():
    rows = [dict(n=5000, k=50, seed=i, arrivals=i, trials=24, peak_rss_bytes=i*50,
                 accuracy=i/10) for i in (1, 2, 3)]
    result, = report.aggregate(rows, ("n", "k"))
    assert result == dict(n=5000, k=50, arrivals=6, trials=72, peak_rss_bytes=150, accuracy=.2)
