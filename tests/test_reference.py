"""Run the JS prototype and replay the exact same inputs through the native extension."""

import json
from pathlib import Path
import subprocess

import numpy as np
from numpy.testing import assert_array_equal
import pytest

import mushroomnet as mn


@pytest.fixture(scope="module")
def reference():
    script = Path(__file__).with_name("js_reference.js")
    return json.loads(subprocess.check_output(["node", str(script)]))


def test_js_visual_reference(reference):
    ref = reference
    table = np.array(ref["wiring"], dtype=np.uint16).reshape(5000, 10)
    assert_array_equal(mn.MushroomBody(seed=123).wiring, table)
    model = mn.MushroomBody(wiring=table, seed=999, adaptive_k=False)
    assert len(ref["frames"]) == 192
    for i, frame in enumerate(ref["frames"]):
        x = np.array(frame["x"], dtype=np.float32)
        assert_array_equal(model.encode(x), frame["active"], err_msg=f"frame {i}")
        model.learn(x, frame["side"])
        if i == 0:
            assert_array_equal(model.weights, ref["firstWeights"])
    assert_array_equal(model.weights, ref["weights"])
    assert model.stats()["samples_seen"] == 192
    query = ref["query"]
    x = np.array(query["x"], dtype=np.float32)
    assert_array_equal(model.encode(x), query["active"])
    assert_array_equal(model.predict(x), query["scores"])
    np.testing.assert_allclose(model.predict(x), [0.44, 0.88], rtol=0, atol=1e-15)


def test_python_camera_and_updates(reference):
    from mushroomnet.visual_homing import training_stream, learn_frames

    model = mn.MushroomBody(adaptive_k=False)
    stream = training_stream()
    updates = learn_frames(model)
    for n, (sample, update, expected) in enumerate(
            zip(stream, updates, reference["frames"], strict=True), 1):
        radius, position, side, features = sample
        assert (update.radius, update.position, update.side) == (radius, position, side)
        assert side == expected["side"]
        assert features.dtype == np.float32
        np.testing.assert_allclose(features, expected["x"], atol=1e-7, rtol=1e-6)
        assert_array_equal(model.encode(features), expected["active"])
        assert update.frame == model.stats()["samples_seen"] == n
        assert (update.left_before, update.right_before) == tuple(expected["before"].values())
        assert (update.left_after, update.right_after) == tuple(expected["after"].values())
    assert_array_equal(model.weights, reference["weights"])


def test_python_routes_match_js(reference):
    from mushroomnet.visual_homing import home, learn_frames

    model = mn.MushroomBody(adaptive_k=False)
    list(learn_frames(model))
    assert len(reference["routes"]) == 24
    for route in reference["routes"]:
        trial = home(model, route["start"], route["tangent"], trained=True)
        assert trial.arrived
        np.testing.assert_allclose(trial.path, route["path"], rtol=0, atol=1e-10)
