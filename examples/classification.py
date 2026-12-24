import numpy as np
import mushroomnet as mn

rng = np.random.default_rng(42)
def sample(labels):
    return np.eye(6)[labels] + rng.normal(0, .22, (len(labels), 6))

m = mn.MushroomBody(6, kc_dim=512, fan_in=3, top_k=16,
                    output_dim=3, learning_rule="count")
y = np.tile([0, 1, 2], 30)
m.fit(sample(y), y)
m.partial_fit(sample(y[:6]), y[:6])
val, unknown = sample(y), sample([3, 4] * 50)
report = m.calibrate(val, y, unknown_data=unknown, target_fpr=.01)
print(report.policy, report.fpr, report.rejection_rate)
test = sample(y)
print(m.score(test, y), m.score(test, y, reject=False))
mixed = sample([0, 1, 2, 5])
print(m.predict_labels(mixed))
print([d.reason for d in m.decide_batch(mixed)])
