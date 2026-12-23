import numpy as np
import mushroomnet as mn

x = np.eye(4, dtype=np.float32)
y = np.array([0, 1, 0, 1])
model = mn.MushroomBody(4, kc_dim=128, fan_in=2, top_k=8, output_dim=2,
                        learning_rule="count", seed=123)
model.fit(x, y)
scores = model.predict_batch(x)
print(scores.argmax(axis=1).tolist())  # [0, 1, 0, 1]

from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as work:
    path = Path(work) / "demo.mnet"
    model.save(path)
    restored = mn.load(path)
    np.testing.assert_array_equal(restored.predict_batch(x), scores)
    np.testing.assert_array_equal(scores.argmax(axis=1), y)
