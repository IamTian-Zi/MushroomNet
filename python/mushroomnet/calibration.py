"""Empirical two-threshold calibration on held-out, fixed model outputs."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .decision import RejectionPolicy, _TOLERANCE


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Counts and rates on the validation data only. Rejections count as misses."""
    policy: RejectionPolicy
    target_fpr: float
    known_count: int
    unknown_count: int
    correct: int
    wrong: int
    false_accepts: int
    applied: bool

    @property
    def accuracy(self):
        return self.correct / self.known_count

    @property
    def rejection_rate(self):
        return (self.known_count - self.correct - self.wrong) / self.known_count

    @property
    def fpr(self):
        return self.false_accepts / self.unknown_count


def _check_options(target_fpr, apply):
    if (isinstance(target_fpr, bool) or not isinstance(target_fpr, Real)
            or not 0 <= target_fpr <= 1):
        raise ValueError("target_fpr must be a finite number in [0, 1]")
    if type(apply) is not bool:
        raise TypeError("apply must be a boolean")


def _cuts(values):
    # An inclusive comparison changes only just above value + tolerance.
    # A saturated metric cannot be rejected by any legal threshold.
    edges = np.nextafter(values + _TOLERANCE, np.inf)
    cuts = np.unique(np.r_[0., edges[edges <= 1.]])
    return cuts, np.searchsorted(cuts, edges, side="left") - 1


def _frontier(f_rank, c_rank, kinds, n_fam, n_conf, max_false, required=None):
    """Sweep from strict to loose familiarity. Confidence only moves up.

    First sweep finds the lowest confidence satisfying the FPR cap at each
    familiarity. Second sweep finds the highest preserving the optimal number
    of correct predictions, minimizing both kinds of errors at that setting.
    Each row enters once and each confidence bucket leaves at most once.
    """
    bins = [[0, 0, 0] for _ in range(n_conf)]
    totals = [0, 0, 0]  # correct, wrong known, accepted unknown
    low = 0
    order = np.argsort(f_rank, kind="stable")[::-1]
    pos = 0
    for f in range(n_fam - 1, -1, -1):
        while pos < len(order) and f_rank[order[pos]] == f:
            i = order[pos]
            pos += 1
            c, k = c_rank[i], kinds[i]
            if c >= low:
                bins[c][k] += 1
                totals[k] += 1
        while low + 1 < n_conf:
            if required is None:
                if totals[2] <= max_false:
                    break
            elif totals[0] - bins[low][0] < required:
                break
            for k in range(3):
                totals[k] -= bins[low][k]
            low += 1
        if totals[2] <= max_false and (required is None or totals[0] == required):
            yield f, low, *totals


def _select(familiarity, confidence, kinds, unknown_count, target_fpr):
    """Exact empirical search in O(n log n) time and O(n) space."""
    f, fr = _cuts(np.asarray(familiarity, dtype=float))
    c, cr = _cuts(np.asarray(confidence, dtype=float))
    # Compare using the reported rate, including cases such as 0.29 * 100.
    cap = int(target_fpr * unknown_count)
    if (cap + 1) / unknown_count <= target_fpr:
        cap += 1
    if cap / unknown_count > target_fpr:
        cap -= 1
    args = (fr, cr, kinds, len(f), len(c), cap)
    optimum = max((r[2] for r in _frontier(*args)), default=None)
    if optimum is None:
        raise ValueError("target_fpr is infeasible even with both thresholds at 1")
    fi, ci, correct, wrong, false = min(
        _frontier(*args, required=optimum),
        key=lambda r: (r[3], r[4], r[0], r[1]))
    return RejectionPolicy(float(f[fi]), float(c[ci])), correct, wrong, false


def _calibrate(known, labels, unknown, target_fpr, apply):
    # A zero-threshold decision still abstains on ties and missing evidence.
    raw = RejectionPolicy(0., 0.)
    familiarity, confidence, kinds = [], [], []
    for (scores, hits), y in ((known, labels), (unknown, None)):
        for i, (row, coverage) in enumerate(zip(scores, hits)):
            d = raw._evaluate(row, coverage)
            if not d.unknown:
                familiarity.append(coverage.max())
                confidence.append(d.confidence)
                kinds.append(2 if y is None else int(d.label != y[i]))
    n = len(unknown[0])
    policy, correct, wrong, false = _select(familiarity, confidence, kinds, n, target_fpr)
    return CalibrationResult(policy, target_fpr, len(labels), n, correct, wrong, false, apply)
