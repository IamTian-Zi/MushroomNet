import csv
import json
import math

import numpy as np
import pytest

import mushroomnet as mn
from mushroomnet.visual_homing import evaluate, learn_frames, save_results


@pytest.fixture(scope="module")
def experiment():
    model = mn.MushroomBody()
    frames = list(learn_frames(model))
    weights = model.weights
    trials = evaluate(model)
    np.testing.assert_array_equal(model.weights, weights)
    assert model.stats()["samples_seen"] == 192
    return frames, trials


def test_pre_update_scores(experiment):
    frames, _ = experiment
    assert len(frames) == 192
    assert frames[0].left_before == frames[0].right_before == 0
    assert frames[1].left_before > 0
    for n, f in enumerate(frames):
        assert (f.radius, f.position, f.side) == ((1., 2.4)[n // 96], n // 2 % 48 + 1, n % 2)
        before = (f.left_before, f.right_before)
        after = (f.left_after, f.right_after)
        assert after[f.side] == 1
        assert before[1-f.side] == after[1-f.side]


def test_matched_trials(experiment):
    _, trials = experiment
    assert len(trials) == 48
    by_key = {(t.start, t.tangent, t.trained): t for t in trials}
    for start in range(1, 13):
        for tangent in (-1, 1):
            trained, empty = (by_key[start, tangent, flag] for flag in (True, False))
            assert trained.path[0] == empty.path[0]
            assert trained.arrived and trained.final_distance <= .43
            assert trained.steps == len(trained.path) - 1 <= 220
            assert all(math.hypot(x, y) > .43 for x, y in trained.path[:-1])
            assert not empty.arrived and empty.steps == 220
            t = (start - 1) * math.tau / 12
            heading = t + tangent * math.pi / 2
            expected = np.array([3 * math.cos(t), 3 * math.sin(t)]) + (
                .09 * np.arange(221)[:, None] * [math.cos(heading), math.sin(heading)])
            np.testing.assert_allclose(empty.path, expected, rtol=0, atol=1e-12)


def test_export(experiment, tmp_path):
    frames, trials = experiment
    save_results(tmp_path, frames, trials)
    for name, size in (("frames", 192), ("trials", 48)):
        with (tmp_path / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            assert len(list(csv.DictReader(stream))) == size
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    data = json.loads(page.split('id="data">')[1].split("</script>")[0])
    assert len(data["frames"]) == 192
    assert len(data["trials"]) == 48
    for record, trial in zip(data["trials"], trials, strict=True):
        np.testing.assert_array_equal(record["path"], trial.path)
