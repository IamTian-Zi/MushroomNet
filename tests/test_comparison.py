"""Check the v0.4 experiment definitions against closed-form special cases."""

import math

import pytest

from experiments.compare_memory import overlap, repeated, shift


def test_repeat_table_and_order():
    rows = list(repeated())
    assert len(rows) == 25
    for r in rows:
        l, n = r["left"], r["right"]
        if not l + n:
            assert r["left_share"] is None and r["left_score"] == r["right_score"] == 0
        elif r["rule"] == "binary":
            assert (r["left_score"], r["right_score"]) == (float(l > 0), float(n > 0))
            assert r["turn"] == int(n > 0) - int(l > 0)
        elif r["rule"] == "count":
            assert r["left_score"] == pytest.approx(l / (l + n))
        else:
            retention = float(r["rule"].split("_")[1])
            expected = retention**n * (1 - retention**l) / (1 - retention**(l + n))
            assert r["left_score"] == pytest.approx(expected)


def test_overlap_vs_analytic_contamination():
    rows = list(overlap())
    assert len(rows) == 100
    for r in rows:
        if r["rule"] in ("binary", "count"):
            ratio = r["ratio"] if r["rule"] == "count" else 1
            fraction = r["overlap"]
            assert r["a_error"] == pytest.approx(fraction / (ratio + fraction))
            assert r["b_error"] == pytest.approx(ratio * fraction / (1 + ratio * fraction))
        if r["overlap"] == 1:
            assert r["mae"] == pytest.approx(.5)


def test_shift_matches_discounted_sums():
    rows = list(shift())
    assert len(rows) == 1210
    for row in rows:
        n, share = row["right_writes"], row["overlap"]
        if row["rule"] == "binary":
            left, right = 1, int(n > 0)
        elif row["rule"] == "count":
            left, right = 100, n
        else:
            d = float(row["rule"].split("_")[1])
            left = math.fsum(d**j for j in range(n, n+100))
            right = math.fsum(d**j for j in range(n))
        assert row["a_left"] == pytest.approx(left / (left + share*right))
        assert row["b_right"] == pytest.approx(right / (share*left + right))
