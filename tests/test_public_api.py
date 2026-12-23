"""Public Python contract and real, unmodified 0.9.5 snapshots."""
import base64
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

import mushroomnet as mn

DATA = Path(__file__).with_name("compat")


def signature(fn):
    sig = inspect.signature(fn)
    return str(sig.replace(return_annotation=inspect.Signature.empty, parameters=[
        p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()
    ]))


def contract(obj):
    if not inspect.isclass(obj):
        return signature(obj)
    result = {} if obj is mn.ForwardState else {"__init__": signature(obj)}
    for name, member in vars(obj).items():
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            result[name] = "read/write" if member.fset else "read"
        elif isinstance(member, (classmethod, staticmethod)):
            result[name] = type(member).__name__ + signature(getattr(obj, name))
        elif inspect.isfunction(member):
            result[name] = signature(member)
        elif name == "STRATEGIES":
            result[name] = list(member)
    return result


def test_public_api():
    api = json.loads((DATA / "api-0.9.5.json").read_text())
    assert set(mn.__all__) == set(api) - {"MushroomLayer"}
    for name in mn.__all__:
        assert contract(getattr(mn, name)) == api[name], name


def test_optional_layer_api():
    pytest.importorskip("torch")
    from mushroomnet.torch import MushroomLayer
    api = json.loads((DATA / "api-0.9.5.json").read_text())
    assert contract(MushroomLayer) == api["MushroomLayer"]


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_095_snapshot_and_continued_learning(rule):
    case = json.loads((DATA / "models-0.9.5.json").read_text())[rule]
    x = np.eye(4, dtype=np.float32)
    raw = base64.b64decode(case["model"])
    model = mn.MushroomBody.from_bytes(raw)
    assert model.learning_rule == rule
    assert model.device == "cpu" and model.topk_algorithm == "auto"
    assert model.to_bytes() == raw
    np.testing.assert_array_equal(model.predict_batch(x), case["before"])
    model.learn(x[3], 1, group="new")
    model.release("old")
    model.forget("old")
    np.testing.assert_array_equal(model.predict_batch(x), case["after"])
    assert model.to_bytes() == base64.b64decode(case["continued"])
