"""Reproduce the visual homing experiment with NumPy and the native memory."""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path

import numpy as np

from . import MushroomBody


# x points right, y down. Angles increase clockwise. Columns: x, y, width, height.
LANDMARKS = np.array([
    [-5, -4, 1.2, 3.7], [-1, -5, .7, 2.2], [3, -4, 1.4, 4.2], [5, -1, .9, 2.6],
    [4, 3, 1.3, 3], [.8, 5, .8, 4], [-3, 4, 1.1, 2], [-5, .6, .7, 3.2],
])
PIXELS = np.arange(32)
AZIMUTHS = (PIXELS - 15.5) * math.tau / 32
NEST_RADIUS = 0.43
MAX_STEPS = 220
STEP_SIZE = 0.09


def camera(x, y, heading, *, landmarks=LANDMARKS):
    """Render a panoramic view and return its 25 x 30 Sobel crop as 750 inputs."""
    u, v, width, height = landmarks.T[:, :, None]
    d = np.maximum(np.hypot(u - x, v - y), 1e-12)
    z = AZIMUTHS - (np.arctan2(v - y, u - x) - heading)
    angle = np.abs(np.arctan2(np.sin(z), np.cos(z)))
    horizontal = np.clip(.5 + (np.arctan(width * .5 / d) - angle) * 32 / math.tau, 0, 1)
    vertical = np.clip(np.minimum(PIXELS - 15 + 16 * (height - 1) / d,
                                  16 - PIXELS + 16 / d), 0, 1)
    raw = (vertical[:, :, None] * horizontal[:, None, :]).max(axis=0)

    # Match the Float32Array image boundaries and double arithmetic of model.js.
    raw = raw.astype(np.float32).astype(np.float64)
    rows = np.roll(raw, 1, axis=1) + 2 * raw + np.roll(raw, -1, axis=1)
    blur = (rows[:-2] + 2 * rows[1:-1] + rows[2:]) / 16
    blur = blur.astype(np.float32).astype(np.float64)
    # blur[0] corresponds to image row 1. Sobel centres span rows 3..27.
    top, mid, bottom = blur[1:26], blur[2:27], blur[3:28]
    dx = (top[:, 2:] + 2 * mid[:, 2:] + bottom[:, 2:]
          - top[:, :-2] - 2 * mid[:, :-2] - bottom[:, :-2])
    dy = (bottom[:, :-2] + 2 * bottom[:, 1:-1] + bottom[:, 2:]
          - top[:, :-2] - 2 * top[:, 1:-1] - top[:, 2:])
    return np.hypot(dx, dy).astype(np.float32).ravel()


def training_stream(*, landmarks=LANDMARKS):
    """Yield (radius, position, label, features) in the original flight order."""
    for radius in (1.0, 2.4):
        for i in range(48):
            t = i * math.tau / 48
            for side in (0, 1):
                # These two tangents put the nest on the left and right respectively.
                heading = t + (2 * side - 1) * math.pi / 2
                yield radius, i + 1, side, camera(radius * math.cos(t), radius * math.sin(t),
                                                  heading, landmarks=landmarks)


@dataclass(frozen=True)
class Frame:
    frame: int
    radius: float
    position: int
    side: int
    left_before: float
    right_before: float
    left_after: float
    right_after: float
    k: int


def learn_frames(model):
    """Learn one frame per iteration, continuing from the supplied memory."""
    for n, (radius, position, side, features) in enumerate(training_stream(), 1):
        state = model.forward(features)
        left, right = map(float, state.output)
        state.learn(side)
        after_left, after_right = map(float, state.read())
        yield Frame(n, radius, position, side, left, right, after_left, after_right, state.k)


@dataclass(frozen=True)
class Trial:
    trained: bool
    start: int
    tangent: int
    arrived: bool
    steps: int
    final_distance: float
    path: list[tuple[float, float]]


def home(model, start, tangent, *, trained, observe=camera, start_radius=3, heading_offset=0):
    """Navigate using only familiarity for steering. Distance only determines arrival."""
    t = (start - 1) * math.tau / 12
    x, y = start_radius * math.cos(t), start_radius * math.sin(t)
    heading = t + tangent * math.pi / 2 + heading_offset
    path = [(x, y)]
    for step in range(1, MAX_STEPS + 1):
        left, right = model.predict(observe(x, y, heading))
        heading += max(-.33, min(.33, (right - left) * 1.5))
        x += STEP_SIZE * math.cos(heading)
        y += STEP_SIZE * math.sin(heading)
        path.append((x, y))
        distance = math.hypot(x, y)
        if distance <= NEST_RADIUS:
            break
    return Trial(trained, start, tangent, distance <= NEST_RADIUS, step, distance, path)


def evaluate(model):
    """Run 24 matched pairs with identical wiring and independent empty memory."""
    wiring = model.wiring
    empty = MushroomBody(kc_dim=wiring.shape[0], fan_in=wiring.shape[1], wiring=wiring,
                         learning_rule=model.learning_rule, decay=model.decay, top_k=model.top_k,
                         adaptive_k=model.adaptive_k, min_k=model.min_k)
    return [home(net, start, tangent, trained=trained)
            for start in range(1, 13)
            for tangent in (-1, 1)
            for trained, net in ((True, model), (False, empty))]


def save_results(output, frames, trials, *, adaptive_k=True):
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("frames", frames), ("trials", trials)):
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            columns = [f.name for f in fields(records[0]) if f.name != "path"]
            writer = csv.writer(stream)
            writer.writerow(columns)
            for record in records:
                writer.writerow([getattr(record, key) for key in columns])

    data = {
        "adaptiveK": adaptive_k,
        "frames": [asdict(frame) for frame in frames],
        "trials": [asdict(trial) for trial in trials],
        "landmarks": LANDMARKS.tolist(),
        "nestRadius": NEST_RADIUS,
        "maxSteps": MAX_STEPS,
    }
    template = Path(__file__).with_name("homing_report.html").read_text(encoding="utf-8")
    report = template.replace("__EXPERIMENT_DATA__", json.dumps(data, allow_nan=False))
    (output / "report.html").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--adaptive-k", action=argparse.BooleanOptionalAction, default=True,
                        help="adapt the number of active KCs to familiarity (default: enabled)")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--min-k", type=int)
    parser.add_argument("--frames", action="store_true", help="print each update as it happens")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("results/v1.0-preview") / ("adaptive" if args.adaptive_k else "fixed")
    model = MushroomBody(seed=123, adaptive_k=args.adaptive_k, top_k=args.top_k, min_k=args.min_k)
    frames = []
    for frame in learn_frames(model):
        frames.append(frame)
        if args.frames:
            print(f"{frame.frame:03d} k={frame.k} r={frame.radius} pos={frame.position:02d} "
                  f"side={'LR'[frame.side]}  ({frame.left_before:.2f}, {frame.right_before:.2f})"
                  f" -> ({frame.left_after:.2f}, {frame.right_after:.2f})", flush=True)
    print(f"Learned {len(frames)} frames. Adaptive K: {model.adaptive_k}, "
          f"mean write K: {model.stats()['mean_write_k']:.2f}. Running 24 matched pairs...", flush=True)
    trials = evaluate(model)
    save_results(args.output, frames, trials, adaptive_k=model.adaptive_k)
    for trained, label in ((True, "Trained"), (False, "Untrained")):
        group = [trial for trial in trials if trial.trained == trained]
        print(f"{label}: {sum(t.arrived for t in group)}/{len(group)} arrived, "
              f"{min(t.steps for t in group)}-{max(t.steps for t in group)} steps")
    print(args.output.resolve() / "report.html")


if __name__ == "__main__":
    main()
