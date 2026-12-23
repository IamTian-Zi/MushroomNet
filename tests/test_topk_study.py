"""Independent CPU reference for the experimental CUDA preselection."""
import numpy as np
import pytest

from benchmarks.topk_study import source


def filter_tile(a, k):
    ids = np.arange(len(a))
    if len(a) >= 128 and k <= 64:
        lo, hi = a.min(), a.max()
        if lo == hi:
            return ids[:k]
        with np.errstate(over="ignore"):
            scale = 127. / (hi-lo)
        if np.isfinite(scale) and scale > 0:
            buckets = np.clip(np.floor((a-lo)*scale),0,127).astype(int)
            cut = np.partition(buckets, -k)[-k]
            keep = ids[buckets >= cut]
            if len(keep)<=128:
                ids = keep
    return ids[np.lexsort((ids, -a[ids]))[:k]]


@pytest.mark.parametrize("k", [1, 31, 50, 64, 65, 128])
def test_filter(k):
    rng = np.random.default_rng(444)
    for n in (128,129,257,1023,1024):
        for a in (rng.standard_normal(n), rng.integers(0,4,n).astype(float),
                  np.zeros(n), rng.random(n)*1.e-315,
                  1 + np.arange(n)*np.finfo(float).eps,
                  np.r_[-1.7e308, rng.random(n-2), 1.7e308],
                  np.r_[np.ones(k-1),np.zeros(n-k+1)]):
            expected = np.argsort(-a,kind="stable")[:k]
            np.testing.assert_array_equal(filter_tile(a, k), expected)


def test_bitonic_tie_order():
    rng = np.random.default_rng(7)
    for n in (1, 49, 50, 64, 96, 127, 128):
        key = np.full(128,-np.inf)
        key[:n] = rng.integers(-2,5,size=n)
        ids = rng.permutation(128)
        t = np.arange(128)
        expected = ids[np.lexsort((ids,-key))]
        for width in [2,4,8,16,32,64,128]:
            gap = width//2
            while gap:
                j = t ^ gap
                best = ((t&width)==0)==((t&gap)==0)
                better = (key[j]>key) | ((key[j]==key) & (ids[j]<ids))
                order = np.where(best==better,j,t)
                key,ids = key[order],ids[order]
                gap //= 2
        np.testing.assert_array_equal(ids,expected)


def test_only_first_stage_changed():
    code = source()
    assert code.count("if (pruning::top(")==1
    assert "Sort(temp.sort).SortDescendingBlockedToStriped" in code
    assert code.count("if constexpr (project)")>=3
