"""Selective prediction on frozen forward scores. These scores are not probabilities."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class Decision:
    label: int | None
    reason: str
    novelty: float
    conflict: float
    confidence: float

    @property
    def unknown(self):
        """True for any abstention, including a conflict on a familiar input."""
        return self.label is None


@dataclass(frozen=True, slots=True)
class RejectionPolicy:
    """Inclusive thresholds calibrated on the binary visual homing validation set."""

    min_familiarity: float = 0.69
    min_confidence: float = 0.33

    def __post_init__(self):
        for name in ("min_familiarity", "min_confidence"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
            object.__setattr__(self, name, float(value))

    def _evaluate(self, scores, coverage):
        winner = int(scores.argmax())
        best = float(scores[winner])
        runner = float(np.partition(scores, -2)[-2]) if scores.size > 1 else 0.0
        familiarity = float(coverage.max())
        conflict = runner / best if best else 0.0
        # A large count at one KC must not lend the winner another channel's coverage.
        confidence = float(coverage[winner]) * (1 - conflict) if best else 0.0
        if not best:
            reason = "no_evidence"
        elif best == runner:
            reason = "tie"
        elif familiarity + _TOLERANCE < self.min_familiarity:
            reason = "novel"
        elif confidence + _TOLERANCE < self.min_confidence:
            reason = "low_confidence"
        else:
            reason = "accepted"
        return Decision(winner if reason == "accepted" else None, reason,
                        1 - familiarity, conflict, confidence)
