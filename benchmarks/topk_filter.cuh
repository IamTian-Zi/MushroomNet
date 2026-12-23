// Experimental first-stage filter for the v0.9.4 projection kernel.
// Called by all 128 lanes after loading their contiguous eight scores.
// On failure the original scores/ids are intact for the full CUB sort.
#include <cub/block/block_scan.cuh>

namespace pruning {
constexpr int lanes = 128;

struct Work {
    double low[4], high[4];
    int hist[lanes], threshold, size;
    double values[lanes];
    int indices[lanes];
    cub::BlockScan<int, lanes>::TempStorage scan;
};

// All comparisons include the KC index, so the compaction order cannot
// affect a tie. Only three of 28 stages cross warp boundaries.
__device__ __forceinline__ void order(Work& w, double& key, int& id) {
    const int t = threadIdx.x;
    #pragma unroll
    for (int width=2; width<=lanes; width*=2) {
        #pragma unroll
        for (int gap=width/2; gap; gap/=2) {
            double other;
            int peer;
            if (gap < 32) {
                other = __shfl_xor_sync(0xffffffffu, key, gap);
                peer = __shfl_xor_sync(0xffffffffu, id, gap);
            } else {
                __syncthreads();
                w.values[t] = key;
                w.indices[t] = id;
                __syncthreads();
                other = w.values[t ^ gap];
                peer = w.indices[t ^ gap];
            }
            const bool prefer_best = ((t & width) == 0) == ((t & gap) == 0);
            const bool better = other > key || (other == key && peer < id);
            if (prefer_best == better) {
                key = other;
                id = peer;
            }
        }
    }
}

__device__ __forceinline__ bool top(Work& w, const double (&keys)[8], int start,
                                    int live, int k, double* out, int* winners) {
    const int t = threadIdx.x;
    // Let the original path handle the short last tile and its padding.
    if (live < lanes || k > 64) return false;
    double lo = CUDART_INF, hi = -CUDART_INF;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        if (t*8+i < live) {
            lo = fmin(lo, keys[i]);
            hi = fmax(hi, keys[i]);
        }
    }
    for (int gap=16; gap; gap/=2) {
        lo = fmin(lo, __shfl_down_sync(0xffffffffu, lo, gap));
        hi = fmax(hi, __shfl_down_sync(0xffffffffu, hi, gap));
    }
    w.hist[t] = 0;
    if (!(t & 31)) {
        w.low[t/32] = lo;
        w.high[t/32] = hi;
    }
    __syncthreads();
    lo = fmin(fmin(w.low[0], w.low[1]), fmin(w.low[2], w.low[3]));
    hi = fmax(fmax(w.high[0], w.high[1]), fmax(w.high[2], w.high[3]));
    if (lo == hi) {
        if (t < k) { out[t] = hi; winners[t] = start+t; }
        return true;
    }
    const double scale = 127. / (hi-lo);
    if (!isfinite(scale) || scale <= 0.) return false;
    // This monotonically increasing map is for filtering only. Keep every
    // score in the boundary bucket; never rank the survivors by bucket.
    int bucket[8];
    #pragma unroll
    for (int i=0; i<8; ++i) {
        bucket[i] = -1;
        if (t*8+i < live) {
            bucket[i] = min(127, max(0, __double2int_rd((keys[i]-lo)*scale)));
            atomicAdd(w.hist + bucket[i], 1);
        }
    }
    __syncthreads();
    const int n = w.hist[127-t];
    int prefix;
    cub::BlockScan<int, lanes>(w.scan).InclusiveSum(n, prefix);
    if (prefix >= k && prefix-n < k) {
        w.threshold = 127-t;
        w.size = prefix;
    }
    __syncthreads();
    const int threshold = w.threshold;
    const int size = w.size;
    if (size > lanes) return false;
    int kept = 0;
    #pragma unroll
    for (int i=0; i<8; ++i) kept += bucket[i] >= threshold;
    // Allocate a unique contiguous range for each contributing thread.
    int pos;
    cub::BlockScan<int, lanes>(w.scan).ExclusiveSum(kept, pos);
    #pragma unroll
    for (int i=0; i<8; ++i) {
        if (bucket[i] >= threshold) {
            w.values[pos] = keys[i];
            w.indices[pos++] = start + t*8 + i;
        }
    }
    __syncthreads();
    double key = t < size ? w.values[t] : -CUDART_INF;
    int id = t < size ? w.indices[t] : 0;
    order(w, key, id);
    if (t < k) { out[t] = key; winners[t] = id; }
    return true;
}
}  // namespace pruning
