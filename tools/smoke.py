"""Run with python -I in a clean environment after pip installation."""
from importlib import metadata, resources, util
import json
from pathlib import Path
import platform
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np
import mushroomnet as mn

assert sys.prefix != sys.base_prefix
assert Path(mn.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert mn.__version__ == metadata.version("mushroomnet") == sys.argv[1]
dist = metadata.distribution("mushroomnet")
assert dist.metadata["License-Expression"] == "Apache-2.0"
assert dist.metadata.get_all("License-File") == ["LICENSE"]
license_path, = [p for p in dist.files if str(p).endswith(".dist-info/licenses/LICENSE")]
assert "Apache License" in license_path.read_text(encoding="utf-8")
assert "torch" not in sys.modules
for asset in ("parallel.cu", "topk_filter.cuh", "homing_report.html"):
    assert resources.files(mn).joinpath(asset).is_file(), asset
runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"))

x = np.eye(4, dtype=np.float32)
y = np.array([0, 1, 0, 1])
for rule in ("binary", "count", "decay"):
    model = mn.MushroomBody(4, 128, 2, 8, 2, learning_rule=rule)
    assert model.forward(x[0]).unknown
    assert model.device == "cpu" and model.adaptive_k and model.topk_algorithm == "auto"
    mn.Trainer(model).fit([(x, y)])
    scores = model.predict_batch(x)
    assert model.decide_batch(x) == [model.forward(row).decide() for row in x]
    assert model.score(x, y, reject=False) == (scores.argmax(1) == y).mean()
    assert model.predict_labels(x).tolist() == [model.predict_label(row) for row in x]
    np.testing.assert_array_equal(scores, np.stack([model.predict(row) for row in x]))
    np.testing.assert_array_equal(scores, model.predict_images(x.reshape(4, 2, 2).astype("uint8")))
    with TemporaryDirectory() as work:
        path = Path(work) / "记忆.mnet"
        model.save(path)
        other = mn.load(path)
        assert model.to_bytes() == other.to_bytes()
        for m in (model, other):
            m.learn(x[1], 0, group="extra")
            assert m.forget("extra") == 1
        assert model.to_bytes() == other.to_bytes()
assert "torch" not in sys.modules
if util.find_spec("torch") is None:
    try:
        from mushroomnet.torch import MushroomLayer
    except ModuleNotFoundError as exc:
        assert exc.name == "torch" and "pip install" in str(exc)
    else:
        raise AssertionError("unexpected torch adapter import")
print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__,
                      os=platform.system(), arch=platform.machine(), version=mn.__version__,
                      torch_installed=util.find_spec("torch") is not None, smoke="passed")))
