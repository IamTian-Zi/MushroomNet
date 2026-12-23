// Batched projection and stable hierarchical Top-K. All kernels run on the
// caller's PyTorch stream. The library owns no device memory or CUDA context.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>
#include "topk_filter.cuh"

namespace {
constexpr int threads = 128;
constexpr int items = 8;
constexpr int tile = threads * items;
using Sort = cub::BlockRadixSort<double, threads, items, int>;

// Flags 1 and 2 report bad features and sums. Flags 4 and 8 record the
// selected row policies. Only auto needs the per-row scratch after status[0].
constexpr int radix = 4, filtered = 8;

__global__ void choose_rows(const double* x, int rows, int d, int* status) {
    const int row = blockIdx.x * (threads/32) + threadIdx.x/32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const double v = x[size_t(row)*d + (size_t(2*lane+1)*d)/64];
    constexpr unsigned mask = 0xffffffffu;
    // Match exact values, including the equivalence of signed zeros.
    const unsigned long long bits = v == 0. ? 0 : __double_as_longlong(v);
#if __CUDA_ARCH__ >= 700
    const unsigned peers = __match_any_sync(mask, bits);
    const bool first = __ffs(peers) == lane+1;
#else
    bool first = true;
    for (int i=0; i<32; ++i) {
        const auto other = __shfl_sync(mask, bits, i);
        if (i < lane && bits == other) first = false;
    }
#endif
    const int unique = __popc(__ballot_sync(mask, first));
    const int nonzero = __popc(__ballot_sync(mask, v != 0.));
    if (!lane) {
        const int choice = unique >= 5 && nonzero >= 8 ? filtered : radix;
        status[row+1] = choice;
        atomicOr(status, choice);
    }
}

__global__ void validate(const double* x, size_t count, int* error) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x)
        if (!isfinite(x[i])) atomicOr(error, 1);
}

// One block per (image, contiguous range of KCs). Sorting equal scores
// stably within a range retains lower ids first. Later passes concatenate
// adjacent sorted ranges in increasing range order, preserving this invariant.
template<bool project, bool allow_filter = false>
__global__ void select_tile(const double* input, const int* indices,
                            double* out, int* winners, int* error,
                            int width, int d, int fan, int k, int stride, int policy) {
    __shared__ union {
        double scores[tile + tile/32];
        typename Sort::TempStorage sort;
    } temp;
    const int lane = threadIdx.x;
    const int start = blockIdx.x * stride;
    const auto row = size_t(blockIdx.y);
    double keys[items];
    int ids[items];
    if constexpr (project) {
        // Contiguous reads of transposed wiring across each warp. Repeated
        // connections remain separate additions in their original order.
        for (int j = lane; j < tile; j += threads) {
            const int kc = start + j;
            double value = -CUDART_INF;
            if (kc < width) {
                value = 0.;
                for (int f = 0; f < fan; ++f) {
                    const int ix = indices[size_t(f)*width + kc];
                    value += input[row*d + ix];
                }
                if (!isfinite(value)) atomicOr(error, 2);
            }
            temp.scores[j + j/32] = value;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int j = lane*items + i;
        const int pos = start + j;
        if constexpr (project) {
            keys[i] = temp.scores[j + j/32];
            ids[i] = pos;
        } else {
            const bool live = j < stride && pos < width;
            keys[i] = live ? input[row*width + pos] : -CUDART_INF;
            ids[i] = live ? indices[row*width + pos] : 0;
        }
    }
    __syncthreads();
    if constexpr (allow_filter) {
        __shared__ pruning::Work work;
        if (policy == filtered || error[row+1] == filtered) {
            const auto offset = (row * gridDim.x + blockIdx.x)*k;
            if (pruning::top(work, keys, start, min(tile, width-start), k,
                             out+offset, winners+offset)) return;
        }
    }
    int begin_bit = 0;
    {
        // Image features often have many common low mantissa bits after
        // summation in double. Find the exact varying bits in parallel.
        // Finite nonnegative keys keep their mantissa in CUB's transform.
        // Negative keys require the full range. Padding sorts last via sign.
        unsigned long long bits = 0;
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            if (keys[i] != -CUDART_INF)
                bits |= static_cast<unsigned long long>(__double_as_longlong(keys[i]));
        }
        __shared__ unsigned long long masks[threads/32];
        for (int s = 16; s; s >>= 1)
            bits |= __shfl_down_sync(0xffffffffu, bits, s);
        if ((lane & 31) == 0) masks[lane/32] = bits;
        __syncthreads();
        bits = masks[0] | masks[1] | masks[2] | masks[3];
        // For all-zero projection tiles only, the original order already
        // breaks ties. Keep padding at -inf in the last partial tile.
        if constexpr (project) {
            if (!bits) {
                if (lane < k) {
                    const auto dst = (row * gridDim.x + blockIdx.x)*k + lane;
                    out[dst] = start+lane < width ? 0. : -CUDART_INF;
                    winners[dst] = start+lane;
                }
                return;
            }
        }
        if (!(bits >> 63))
            begin_bit = bits ? ((__ffsll(bits) - 1) & ~3) : 60;
    }
    Sort(temp.sort).SortDescendingBlockedToStriped(keys, ids, begin_bit, 64);
    // k <= threads. Only the first stripe leaves the block.
    if (lane < k) {
        const auto dst = (row * gridDim.x + blockIdx.x)*k + lane;
        out[dst] = keys[0];
        winners[dst] = ids[0];
    }
}

// One block per image. Each channel has its own thread and accumulates in
// the same order as the native reader, including half-integer K boundaries.
__global__ void readout(const int* ids, const void* weights, double* result,
                        int n, int k, int min_k, int channels, bool binary) {
    const int c = threadIdx.x;
    ids += size_t(blockIdx.x)*k;
    result += size_t(blockIdx.x)*channels;
    __shared__ double sum[threads];
    __shared__ int selected;
    double hits = 0.;
    if (c < channels && min_k < k) {
        for (int j = 0; j < k; ++j) {
            const auto index = size_t(c)*n + ids[j];
            hits += binary ? 1.0 - static_cast<const unsigned char*>(weights)[index]
                           : fmin(1., static_cast<const double*>(weights)[index]);
        }
    }
    sum[c] = hits;
    __syncthreads();
    if (!c) {
        double best = 0.;
        for (int i = 0; i < channels; ++i) best = fmax(best, sum[i]);
        selected = k - int(round((k-min_k)*best/k));
    }
    __syncthreads();
    if (c < channels) {
        double raw = 0.;
        for (int j = 0; j < selected; ++j) {
            const auto index = size_t(c)*n + ids[j];
            raw += binary ? static_cast<const unsigned char*>(weights)[index]
                          : static_cast<const double*>(weights)[index];
        }
        sum[c] = binary ? 1. - raw/selected : raw/selected;
    }
    __syncthreads();
    if (c < channels) {
        double total = 0.;
        if (!binary) for (int i = 0; i < channels; ++i) total += sum[i];
        result[c] = total > 0. ? sum[c]/total : sum[c];
    }
}
}  // namespace

extern "C" int mn_select(cudaStream_t stream, const double* x, const int* table,
                         double* values, int* ids, int* error, int rows, int n,
                         int d, int fan, int k, int policy) {
    const bool project = policy != 0;
    const int stride = project ? tile : (tile/k)*k;
    const dim3 grid((n-1)/stride+1, rows);
    if (project) {
        const size_t checks = (size_t(rows)*d+255)/256;
        validate<<<checks > 4096 ? 4096 : unsigned(checks), 256, 0, stream>>>(x, size_t(rows)*d, error);
        if (policy == 1)
            choose_rows<<<(rows+3)/4, threads, 0, stream>>>(x, rows, d, error);
        if (policy != radix)
            select_tile<true, true><<<grid, threads, 0, stream>>>(x, table, values, ids, error, n, d, fan, k, stride, policy);
        else
            select_tile<true><<<grid, threads, 0, stream>>>(x, table, values, ids, error, n, d, fan, k, stride, policy);
    } else {
        select_tile<false><<<grid, threads, 0, stream>>>(x, table, values, ids, error, n, d, fan, k, stride, policy);
    }
    return int(cudaGetLastError());
}

extern "C" int mn_read(cudaStream_t stream, const int* ids, const void* weights,
                       double* output, int rows, int n, int k, int min_k, int channels, int binary) {
    readout<<<rows, threads, 0, stream>>>(ids, weights, output, n, k, min_k, channels, binary);
    return int(cudaGetLastError());
}
