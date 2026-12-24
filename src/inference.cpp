#include "mushroomnet/mushroom_body.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define MUSHROOMNET_AVX2 1
#include <immintrin.h>
#if defined(__x86_64__) && (defined(__clang__) || __GNUC__ >= 9)
#define MUSHROOMNET_AVX512BW 1
#endif
#endif

namespace mushroomnet {
namespace {

struct Candidate {
    double score;
    Index id;
};

bool better(const Candidate& a, const Candidate& b) {
    return a.score == b.score ? a.id < b.id : a.score > b.score;
}

// K entries per row, with the worst winner at the root. IDs arrive in
// increasing order, so a later score equal to the cutoff cannot displace it.
class Winners {
    std::vector<Candidate> heap_;
    Index k_;
public:
    explicit Winners(Index k) : k_(k) { heap_.reserve(k); }

    double cutoff() const {
        return heap_.size() == k_ ? heap_.front().score : -std::numeric_limits<double>::infinity();
    }

    void offer(double score, Index id) {
        if (heap_.size() < k_) {
            heap_.push_back({score, id});
            if (heap_.size() == k_)
                std::make_heap(heap_.begin(), heap_.end(), better);
        } else if (score > heap_.front().score) {
            // Replacing the root only needs one downward pass.
            const Candidate incoming{score, id};
            std::size_t pos = 0;
            while (pos < k_ / 2) {
                auto child = 2 * pos + 1;
                if (child + 1 < k_ && better(heap_[child], heap_[child + 1]))
                    ++child;
                if (!better(incoming, heap_[child])) break;
                heap_[pos] = heap_[child];
                pos = child;
            }
            heap_[pos] = incoming;
        }
    }

    void finish(Indices& ids) {
        std::sort_heap(heap_.begin(), heap_.end(), better);
        ids.resize(k_);
        for (Index i = 0; i < k_; ++i)
            ids[i] = heap_[i].id;
        heap_.clear();
    }
};

template <typename Feature>
void validate(const Feature* x, std::size_t count) {
    if (!std::all_of(x, x + count, [](Feature v) { return std::isfinite(v); }))
        throw std::invalid_argument("expected finite features");
}

template <Index FixedFan = 0, typename Entry>
void project_scalar(const Config& c, const Entry* table, const double* x, Winners& winners,
                    Index start = 0) {
    const Index n = c.kc_dim, fan = FixedFan ? FixedFan : c.fan_in;
    for (Index j = start; j < n; ++j) {
        double score = 0;
        for (Index i = 0; i < fan; ++i)
            score += x[*table++];
        if (!std::isfinite(score))
            throw std::overflow_error("non-finite KC sum");
        winners.offer(score, j);
    }
}

// A common power of two changes no rankings. Use integer lanes only if every
// input is exactly representable AND every possible ten-term sum fits int16.
// The exponent guard keeps all nonzero intermediates finite and normal.
template <typename Feature>
bool exact_grid(const Feature* x, Index dim, std::int16_t* grid) {
    double largest = 0;
    for (Index i = 0; i < dim; ++i) largest = std::max(largest, std::abs(double(x[i])));
    int exponent = 0;
    std::frexp(largest, &exponent);
    if (exponent < -970 || exponent > 970) return false;
    const double scale = std::ldexp(1.0, 11 - exponent);
    for (Index i = 0; i < dim; ++i) {
        const double value = x[i] * scale;
        const auto word = static_cast<std::int16_t>(value);
        if (word != value || (word == 0 && x[i] != 0)) return false;
        grid[i] = word;
    }
    return true;
}

// Portable counterpart for small discrete inputs. The highest histogram
// buckets containing at least K cells give a conservative cutoff. Keep the
// whole boundary bucket to let the ordinary stable heap resolve the order.
void project_grid(const Config& c, const std::uint16_t* table,
                  const std::int16_t* grid, Winners& winners) {
    constexpr Index tile = 8192;
    std::int16_t scores[tile];
    for (Index base = 0; base < c.kc_dim; ) {
        const Index n = std::min(tile, c.kc_dim - base);
        Index bins[321] = {};
        for (Index i = 0; i < n; ++i, table += 10) {
            int sum = 0;
            for (int j = 0; j < 10; ++j) sum += grid[table[j]];
            scores[i] = static_cast<std::int16_t>(sum);
            ++bins[(sum + 20480) / 128];
        }
        Index count = 0;
        int bin = 321;
        while (bin && count < c.top_k) count += bins[--bin];
        const int floor = bin * 128 - 20480;
        for (Index i = 0; i < n; ++i)
            if (scores[i] >= floor) winners.offer(scores[i], base + i);
        base += n;
    }
}

#ifdef MUSHROOMNET_AVX2
// Each of the 128 maxima comes from a disjoint set of cells. Their Kth
// largest is a lower bound on the true Kth score, even for repeated inputs.
// Keep all ties at the bound and feed candidates in ascending ID order.
constexpr Index buckets = 128;

bool float_shape(const Config& c) {
    return c.fan_in == 10 && c.input_dim <= 1024 && c.top_k <= 64 &&
           c.kc_dim >= 1024 && c.kc_dim <= 8192;
}

template <Index Width>
double candidate_floor(const double* maxima, Index k) {
    double values[buckets];
    for (Index j = 0; j < buckets; ++j) values[j] = maxima[j*Width];
    auto kth = values + buckets - k;
    std::nth_element(values, kth, values + buckets);
    return *kth;
}
#endif

#ifdef MUSHROOMNET_AVX512BW
constexpr Index id_bits = 13;
constexpr Index word_tile = 1u << id_bits;
constexpr Index rank_limit = 64;

bool wide_float(const Config& c) {
    return float_shape(c) && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("popcnt");
}

// Rank the small filtered set directly. IDs arrive in increasing order, so
// earlier entries beat equal later ones. A loose bound (including long ties)
// switches to the usual bounded heap; it never truncates possible winners.
struct FloatCandidates {
    static constexpr Index limit = 96;
    alignas(64) double scores[limit];
    Index ids[limit], count = 0;

    void add(double value, Index id, Winners& heap) {
        if (count < limit) {
            scores[count] = value;
            ids[count++] = id;
            return;
        }
        if (count == limit) {
            for (Index i = 0; i < count; ++i) heap.offer(scores[i], ids[i]);
            ++count;
        }
        heap.offer(value, id);
    }

    __attribute__((target("avx512f,popcnt")))
    void finish(Indices& out, Index k, Winners& heap) {
        if (count > limit) return heap.finish(out);
        std::fill(scores + count, scores + ((count+7)/8)*8, -std::numeric_limits<double>::infinity());
        out.resize(k);
        for (Index i = 0; i < count; ++i) {
            const auto value = _mm512_set1_pd(scores[i]);
            Index rank = 0;
            Index j = 0;
            for (; j + 8 <= i; j += 8)
                rank += __builtin_popcount(_mm512_cmp_pd_mask(_mm512_load_pd(scores+j), value, _CMP_GE_OQ));
            const auto block = _mm512_load_pd(scores+j);
            const unsigned before = (1u << (i-j)) - 1;
            rank += __builtin_popcount(_mm512_cmp_pd_mask(block, value, _CMP_GT_OQ)
                                    | (_mm512_cmp_pd_mask(block, value, _CMP_EQ_OQ) & before));
            for (j += 8; j < count; j += 8)
                rank += __builtin_popcount(_mm512_cmp_pd_mask(_mm512_load_pd(scores+j), value, _CMP_GT_OQ));
            if (rank < k) out[rank] = ids[i];
        }
    }
};

template <bool Blocked, typename Entry>
__attribute__((target("avx512f,popcnt")))
void project_eight(const Config& c, const Entry* table, const double* packed,
                   double* scores, Winners* winners, Indices* ids) {
    FloatCandidates candidates[8];
    alignas(64) double maxima[buckets * 8];
    std::fill_n(maxima, buckets * 8, -std::numeric_limits<double>::infinity());
    const auto max = _mm512_set1_pd(std::numeric_limits<double>::max());
    for (Index j = 0; j < c.kc_dim; ++j) {
        const auto* row = table + j*10;
        Index stride = 1;
        if constexpr (Blocked) {
            if (j < c.kc_dim / 32 * 32) {
                row = table + (j/32)*320 + j%32;
                stride = 32;
            }
        }
        auto sum = _mm512_setzero_pd();
        for (Index i = 0; i < 10; ++i)
            sum = _mm512_add_pd(sum, _mm512_loadu_pd(packed + 8*row[i*stride]));
        if (_mm512_cmp_pd_mask(_mm512_abs_pd(sum), max, _CMP_NLE_UQ))
            throw std::overflow_error("non-finite KC sum");
        _mm512_storeu_pd(scores + j*8, sum);
        auto* m = maxima + (j % buckets)*8;
        _mm512_store_pd(m, _mm512_max_pd(_mm512_load_pd(m), sum));
    }
    // Each accepted midpoint has at least K distinct witnesses. Six passes
    // tighten this safe lower bound. Convergence is not needed for correctness.
    auto low = _mm512_load_pd(maxima), high = low;
    for (Index i = 1; i < buckets; ++i) {
        const auto v = _mm512_load_pd(maxima + i*8);
        low = _mm512_min_pd(v, low);
        high = _mm512_max_pd(v, high);
    }
    const auto half = _mm512_set1_pd(.5);
    const auto one = _mm512_set1_epi64(1);
    for (int pass = 0; pass < 6; ++pass) {
        const auto mid = _mm512_add_pd(_mm512_mul_pd(low, half), _mm512_mul_pd(high, half));
        auto count = _mm512_setzero_si512();
        for (Index i = 0; i < buckets; ++i) {
            const auto v = _mm512_load_pd(maxima + i*8);
            const auto mask = _mm512_cmp_pd_mask(v, mid, _CMP_GE_OQ);
            count = _mm512_mask_add_epi64(count, mask, count, one);
        }
        const auto keep = _mm512_cmpge_epi64_mask(count, _mm512_set1_epi64(c.top_k));
        low = _mm512_mask_mov_pd(low, keep, mid);
        high = _mm512_mask_mov_pd(mid, keep, high);
    }
    const auto threshold = low;
    for (Index j = 0; j < c.kc_dim; ++j) {
        const auto v = _mm512_loadu_pd(scores + j*8);
        unsigned mask = _mm512_cmp_pd_mask(v, threshold, _CMP_GE_OQ);
        while (mask) {
            const unsigned lane = __builtin_ctz(mask);
            candidates[lane].add(scores[j*8+lane], j, winners[lane]);
            mask &= mask - 1;
        }
    }
    for (int lane = 0; lane < 8; ++lane)
        candidates[lane].finish(ids[lane], c.top_k, winners[lane]);
}

// On a single row, preserve the inexpensive scalar feature loads; use SIMD
// for the block maxima and comparisons only. The tail joins the same heap.
template <bool Blocked>
__attribute__((target("avx512f,popcnt")))
void project_one(const Config& c, const std::uint16_t* table,
                 const double* x, Winners& winners) {
    alignas(64) double scores[word_tile], maxima[buckets];
    std::fill_n(maxima, buckets, -std::numeric_limits<double>::infinity());
    const Index end = c.kc_dim / 32 * 32;
    const auto max = _mm512_set1_pd(std::numeric_limits<double>::max());
    for (Index i = 0; i < end; i += 32, table += 320) {
        for (Index lane = 0; lane < 32; ++lane) {
            double sum = 0;
            for (Index j = 0; j < 10; ++j)
                sum += x[table[Blocked ? j*32 + lane : lane*10 + j]];
            scores[i+lane] = sum;
        }
        for (Index lane = 0; lane < 32; lane += 8) {
            auto sum = _mm512_load_pd(scores+i+lane);
            if (_mm512_cmp_pd_mask(_mm512_abs_pd(sum), max, _CMP_NLE_UQ))
                throw std::overflow_error("non-finite KC sum");
            auto* m = maxima + i%buckets + lane;
            _mm512_store_pd(m, _mm512_max_pd(_mm512_load_pd(m), sum));
        }
    }
    const auto cutoff = _mm512_set1_pd(candidate_floor<1>(maxima, c.top_k));
    for (Index i = 0; i < end; i += 8) {
        unsigned mask = _mm512_cmp_pd_mask(_mm512_load_pd(scores+i), cutoff, _CMP_GE_OQ);
        while (mask) {
            const Index id = i + __builtin_ctz(mask);
            winners.offer(scores[id], id);
            mask &= mask - 1;
        }
    }
    project_scalar<10>(c, table, x, winners, end);
}

bool pair_shape(const Config& c) {
    return c.kc_dim <= word_tile && c.top_k <= rank_limit;
}

struct WordCut {
    short value;
    Index above;
};

// Find the exact Kth score in a tile of complete vectors. Early termination is
// safe because the count only increases. Equal scores still enter in ID order.
template <bool Scaled = false>
__attribute__((target("avx512f,avx512bw,popcnt")))
WordCut kth_word(const std::int16_t* scores, Index n, Index k, int step = 1) {
    const int unit = Scaled ? step : 1;
    int low = -20480 / unit, high = 20480 / unit;
    Index above = 0;
    while (low < high) {
        const int mid = low + (high - low + 1) / 2;
        const auto threshold = _mm512_set1_epi16(static_cast<short>(mid * unit));
        Index count = 0;
        for (Index i = 0; i < n && count < k; i += 32) {
            const auto v = _mm512_load_si512(scores + i);
            count += __builtin_popcount(_mm512_cmpge_epi16_mask(v, threshold));
        }
        if (count >= k) low = mid;
        else {
            // Failed probes always scan the whole tile. At convergence the
            // last such probe was one step above the Kth score.
            if constexpr (Scaled) above = count;
            high = mid - 1;
        }
    }
    return {static_cast<short>(low * unit), above};
}

// Sparse matrix-vector product. Two registers hold the entire input, and each
// table load supplies the next connection for 32 separate Kenyon cells.
__attribute__((target("avx512f,avx512bw,popcnt")))
void project_words(const Config& c, const std::uint16_t* table,
                   const std::int16_t* x, Winners& winners) {
    const auto lo = _mm512_loadu_si512(x);
    const auto hi = _mm512_loadu_si512(x + 32);
    const Index end = c.kc_dim / 32 * 32;
    alignas(64) std::int16_t scores[word_tile];
    for (Index base = 0; base < end; ) {
        const Index n = std::min(word_tile, end - base);
        for (Index i = 0; i < n; i += 32, table += 320) {
            auto sum = _mm512_setzero_si512();
            for (int j = 0; j < 10; ++j) {
                const auto ids = _mm512_loadu_si512(table + 32*j);
                sum = _mm512_add_epi16(sum, _mm512_permutex2var_epi16(lo, ids, hi));
            }
            _mm512_store_si512(scores + i, sum);
        }
        // No score below the local Kth can win globally. Further prune ties
        // once the heap already has K earlier winners at least as good.
        const double floor = c.top_k < n ? kth_word(scores, n, c.top_k).value - 1 : -32768;
        for (Index i = 0; i < n; i += 32) {
            const auto cutoff = static_cast<short>(std::max(floor, winners.cutoff()));
            const auto v = _mm512_load_si512(scores + i);
            unsigned mask = _mm512_cmpgt_epi16_mask(v, _mm512_set1_epi16(cutoff));
            while (mask) {
                const Index id = i + __builtin_ctz(mask);
                winners.offer(scores[id], base + id);
                mask &= mask - 1;
            }
        }
        base += n;
    }
    for (Index i = end; i < c.kc_dim; ++i) {
        int sum = 0;
        for (int j = 0; j < 10; ++j) sum += x[*table++];
        winners.offer(sum, i);
    }
}

// Padded scores are below the search range. Only strictly better cells
// need sorting, and their number is always less than K.
__attribute__((target("avx512f,avx512bw,popcnt")))
void select_words(const std::int16_t* scores, Index padded, Index k, int step, Indices& ids) {
    const auto [value, above] = kth_word<true>(scores, padded, k, step);
    // The lower 13 bits hold the KC ID. Distinct keys allow a parallel rank
    // calculation without a heap. Ties at the cutoff already arrive in order.
    alignas(64) Index keys[rank_limit];
    ids.resize(k);
    const auto cutoff = _mm512_set1_epi16(value);
    Index used = 0, next = above;
    for (Index i = 0; i < padded && (used < above || next < k); i += 32) {
        const auto v = _mm512_load_si512(scores + i);
        unsigned greater = _mm512_cmpgt_epi16_mask(v, cutoff);
        while (greater) {
            const Index id = i + __builtin_ctz(greater);
            keys[used++] = (Index(32767 - scores[id]) << id_bits) | id;
            greater &= greater - 1;
        }
        if (next < k) {
            unsigned equal = _mm512_cmpeq_epi16_mask(v, cutoff);
            while (equal && next < k) {
                ids[next++] = i + __builtin_ctz(equal);
                equal &= equal - 1;
            }
        }
    }
    std::fill(keys + used, keys + rank_limit, std::numeric_limits<Index>::max());
    for (Index i = 0; i < used; ++i) {
        auto key = _mm512_set1_epi32(static_cast<int>(keys[i]));
        Index rank = 0;
        for (Index j = 0; j < used; j += 16)
            rank += __builtin_popcount(_mm512_cmplt_epu32_mask(_mm512_load_si512(keys + j), key));
        ids[rank] = keys[i] & (word_tile - 1);
    }
}

// Load each block of connections once for several independent samples.
__attribute__((target("avx512f,avx512bw,popcnt")))
void project_pair(const Config& c, const std::uint16_t* table,
                  const std::int16_t (*grid)[64], Indices* ids) {
    constexpr int Rows = 2;
    alignas(64) std::int16_t scores[Rows][word_tile];
    __m512i lo[Rows], hi[Rows];
    for (int r = 0; r < Rows; ++r) {
        lo[r] = _mm512_loadu_si512(grid[r]);
        hi[r] = _mm512_loadu_si512(grid[r] + 32);
    }
    const Index end = c.kc_dim / 32 * 32;
    for (Index i = 0; i < end; i += 32, table += 320) {
        __m512i sums[Rows] = {};
        for (int j = 0; j < 10; ++j) {
            const auto connections = _mm512_loadu_si512(table + j*32);
            for (int r = 0; r < Rows; ++r)
                sums[r] = _mm512_add_epi16(sums[r],
                    _mm512_permutex2var_epi16(lo[r], connections, hi[r]));
        }
        for (int r = 0; r < Rows; ++r)
            _mm512_store_si512(scores[r] + i, sums[r]);
    }
    const Index padded = (c.kc_dim + 31) / 32 * 32;
    for (int r = 0; r < Rows; ++r) {
        for (Index i = end; i < c.kc_dim; ++i) {
            int sum = 0;
            for (int j = 0; j < 10; ++j) sum += grid[r][table[(i-end)*10+j]];
            scores[r][i] = static_cast<short>(sum);
        }
        std::fill(scores[r] + c.kc_dim, scores[r] + padded, std::int16_t(-32768));
        // Every score is a multiple of the same power of two as the input.
        // For an all-zero row any step works. All steps here divide 20480.
        unsigned bits = 0;
        for (Index j = 0; j < c.input_dim; ++j)
            bits |= static_cast<unsigned>(grid[r][j]);
        const int step = bits ? 1 << __builtin_ctz(bits) : 2048;
        select_words(scores[r], padded, c.top_k, step, ids[r]);
    }
}
#endif

template <typename Entry>
void project(const Config& c, const Entry* table, const double* x, Winners& winners,
             bool blocked, bool simd = true) {
    if constexpr (std::is_same_v<Entry, std::uint16_t>) {
        if (blocked) {
#ifdef MUSHROOMNET_AVX512BW
            alignas(64) std::int16_t grid[64] = {};
            if (simd && exact_grid(x, c.input_dim, grid))
                return project_words(c, table, grid, winners);
            if (simd && float_shape(c))
                return project_one<true>(c, table, x, winners);
#endif
            const Index end = c.kc_dim / 32 * 32;
            for (Index base = 0; base < end; base += 32, table += 320) {
                for (unsigned i = 0; i < 32; ++i) {
                    double sum = 0;
                    for (unsigned j = 0; j < 10; ++j) sum += x[table[j*32+i]];
                    if (!std::isfinite(sum)) throw std::overflow_error("non-finite KC sum");
                    winners.offer(sum, base + i);
                }
            }
            return project_scalar<10>(c, table, x, winners, end);
        }
        if (simd && c.input_dim <= 256 && c.fan_in == 10 && c.kc_dim >= 2048 && c.top_k <= 128) {
            std::int16_t grid[256];
            if (exact_grid(x, c.input_dim, grid))
                return project_grid(c, table, grid, winners);
        }
#ifdef MUSHROOMNET_AVX512BW
        if (simd && wide_float(c))
            return project_one<false>(c, table, x, winners);
#endif
    }
    // Let the compiler unroll the common fixed fan-in without reassociating sums.
    if (c.fan_in == 10)
        project_scalar<10>(c, table, x, winners);
    else
        project_scalar(c, table, x, winners);
}

#ifdef MUSHROOMNET_AVX2
// Each lane is a separate frame. The ordered additions for one KC are
// identical to the scalar kernel, including repeated input connections.
template <Index FixedFan, Index Stride, bool Buffered = false, typename Entry>
__attribute__((target("avx2")))
void project_four_range(const Config& c, const Entry* table, const double* packed,
                        std::array<Winners, 4>& winners, Index first, Index end,
                        double* scores = nullptr, double* maxima = nullptr) {
    const Index fan = FixedFan ? FixedFan : c.fan_in;
    auto cutoff = _mm256_setr_pd(winners[0].cutoff(), winners[1].cutoff(),
                                 winners[2].cutoff(), winners[3].cutoff());
    const auto max = _mm256_set1_pd(std::numeric_limits<double>::max());
    for (Index j = first; j < end; ++j) {
        auto score = _mm256_setzero_pd();
        const auto* row = table + std::size_t{j / Stride} * (fan * Stride) + j % Stride;
        for (Index i = 0; i < fan; ++i)
            score = _mm256_add_pd(score, _mm256_loadu_pd(packed + std::size_t{4} * row[i*Stride]));
        const auto magnitude = _mm256_andnot_pd(_mm256_set1_pd(-0.0), score);
        if (_mm256_movemask_pd(_mm256_cmp_pd(magnitude, max, _CMP_NLE_UQ)))
            throw std::overflow_error("non-finite KC sum");
        if constexpr (Buffered) {
            _mm256_storeu_pd(scores + 4*j, score);
            auto* m = maxima + (j % buckets)*4;
            _mm256_store_pd(m, _mm256_max_pd(_mm256_load_pd(m), score));
            continue;
        }
        if (!_mm256_movemask_pd(_mm256_cmp_pd(score, cutoff, _CMP_GT_OQ)))
            continue;
        double values[4];
        _mm256_storeu_pd(values, score);
        for (int lane = 0; lane < 4; ++lane)
            winners[lane].offer(values[lane], j);
        cutoff = _mm256_setr_pd(winners[0].cutoff(), winners[1].cutoff(),
                                winners[2].cutoff(), winners[3].cutoff());
    }
}

template <typename Entry>
__attribute__((target("avx2")))
void project_four_buffered(const Config& c, const Entry* table, Index split,
                           const double* packed, double* scores, std::array<Winners, 4>& winners) {
    alignas(32) double maxima[buckets * 4];
    std::fill_n(maxima, buckets * 4, -std::numeric_limits<double>::infinity());
    if (split)
        project_four_range<10, 32, true>(c, table, packed, winners, 0, split, scores, maxima);
    project_four_range<10, 1, true>(c, table, packed, winners, split, c.kc_dim, scores, maxima);
    const auto cutoff = _mm256_setr_pd(candidate_floor<4>(maxima, c.top_k),
                                       candidate_floor<4>(maxima+1, c.top_k),
                                       candidate_floor<4>(maxima+2, c.top_k),
                                       candidate_floor<4>(maxima+3, c.top_k));
    for (Index j = 0; j < c.kc_dim; ++j) {
        const auto v = _mm256_loadu_pd(scores + j*4);
        unsigned mask = _mm256_movemask_pd(_mm256_cmp_pd(v, cutoff, _CMP_GE_OQ));
        while (mask) {
            const unsigned lane = __builtin_ctz(mask);
            winners[lane].offer(scores[j*4+lane], j);
            mask &= mask - 1;
        }
    }
}
#endif

std::size_t result_size(std::size_t rows, const Config& c) {
    if (rows > Values{}.max_size() / std::max(c.input_dim, c.output_dim))
        throw std::length_error("batch too large");
    return rows * c.output_dim;
}

}  // namespace

bool MushroomBody::block_projection(const Config& c) {
#ifdef MUSHROOMNET_AVX512BW
    return c.input_dim <= 64 && c.fan_in == 10 && c.kc_dim >= 512
        && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("popcnt");
#else
    return false;
#endif
}

bool MushroomBody::simd_available() {
#ifdef MUSHROOMNET_AVX2
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

void MushroomBody::adapt(Indices& ids) const {
    if (config_.adaptive_k && config_.min_k < config_.top_k && samples_seen_)
        ids.resize(select_k(ids));
}

Indices MushroomBody::encode(const Values& x) const {
    if (x.size() != config_.input_dim)
        throw std::invalid_argument("expected input_dim features");
    validate(x.data(), x.size());
    Winners winners(config_.top_k);
    std::visit([&](const auto& t) { project(config_, t.data(), x.data(), winners, blocked_); }, wiring_);
    Indices ids;
    winners.finish(ids);
    adapt(ids);
    return ids;
}

Values MushroomBody::predict_batch(const Values& x, Index threads, bool simd) const {
    if (x.size() % config_.input_dim)
        throw std::invalid_argument("incomplete input row");
    const auto rows = x.size() / config_.input_dim;
    Values result(result_size(rows, config_));
    predict_batch_into(x.data(), rows, result.data(), threads, simd);
    return result;
}

template <typename Feature>
void MushroomBody::predict_batch_into(const Feature* x, std::size_t rows, double* output,
                                      Index threads, bool simd) const {
    predict_batch_with_coverage_into(x, rows, output, nullptr, threads, simd);
}

template <typename Feature>
void MushroomBody::predict_batch_with_coverage_into(const Feature* x, std::size_t rows,
        double* output, double* coverage, Index threads, bool simd) const {
    if (!rows) return;
    if (!x || !output) throw std::invalid_argument("missing batch buffer");
    const auto& c = config_;
    result_size(rows, c);
    validate(x, rows * c.input_dim);
    const std::size_t width = simd && rows >= 4 && simd_available() ? 4 : 1;
    const auto blocks = (rows + width - 1) / width;
    static const auto hardware = std::max(1u, std::thread::hardware_concurrency());
    // Avoid thread launch overhead for short batches. Explicit requests are
    // bounded by the machine and available independent blocks.
    std::size_t rows_per_worker = 32;
#ifdef MUSHROOMNET_AVX512BW
    // The fast kernels finish short batches faster than launching extra
    // workers. Sample one group for scheduling only. Every group still checks
    // its own grid eligibility, including heterogeneous batches.
    if (!threads && width == 4 && rows >= 64 && wide_float(c))
        rows_per_worker = 64;
    if (!threads && width == 4 && rows >= 64 && blocked_ && pair_shape(c)) {
        std::int16_t probe[64];
        int lane = 0;
        while (lane < 4 && exact_grid(x + lane*c.input_dim, c.input_dim, probe))
            ++lane;
        if (lane == 4) rows_per_worker = 128;
    }
#endif
    const auto requested = threads ? threads : std::max<std::size_t>(1, rows / rows_per_worker);
    const auto workers = std::min<std::size_t>({blocks, hardware, requested});
    auto work = [&](std::size_t worker) {
        const auto first = (blocks / workers) * worker + std::min(worker, blocks % workers);
        const auto end = first + blocks / workers + (worker < blocks % workers);
        Indices ids;
        Values hits;
        auto read_row = [&](Indices& active, std::size_t row) {
            adapt(active);
            const bool binary = c.rule == LearningRule::Binary;
            const auto scores = read_selected(active, true, coverage && !binary ? &hits : nullptr);
            std::copy(scores.begin(), scores.end(), output + row * c.output_dim);
            if (coverage) {
                // Use exactly the same binary rounding as ForwardState::coverage().
                const auto& values = binary ? scores : hits;
                std::copy(values.begin(), values.end(), coverage + row * c.output_dim);
            }
        };
        auto emit = [&](Winners& winners, std::size_t row) {
            winners.finish(ids);
            read_row(ids, row);
        };
        std::visit([&](const auto& table) {
            std::size_t row = first * width;
            const auto limit = std::min(end * width, rows);
#ifdef MUSHROOMNET_AVX2
            if (width == 4 && row + 4 <= limit) {
                const auto k = c.top_k;
                std::array<Winners, 4> heaps{Winners(k), Winners(k), Winners(k), Winners(k)};
                const std::size_t d = c.input_dim;
                Values packed(4 * d);
                const bool buffered = float_shape(c);
                std::unique_ptr<double[]> scratch;
#ifdef MUSHROOMNET_AVX512BW
                std::array<Indices, 2> active;
                const bool wide = wide_float(c);
                std::vector<Winners> batch;
                Indices results[8];
#endif
                while (row + 4 <= limit) {
#ifdef MUSHROOMNET_AVX512BW
                    if constexpr (std::is_same_v<typename std::decay_t<decltype(table)>::value_type,
                                                 std::uint16_t>) {
                        if (blocked_) {
                            alignas(64) std::int16_t grids[4][64] = {};
                            int ready = 0;
                            while (ready < 4 && exact_grid(x + (row+ready)*d, c.input_dim, grids[ready]))
                                ++ready;
                            if (ready == 4) {
                                if (pair_shape(c)) {
                                    for (int lane = 0; lane < 4; lane += 2) {
                                        project_pair(c, table.data(), grids + lane, active.data());
                                        read_row(active[0], row + lane);
                                        read_row(active[1], row + lane + 1);
                                    }
                                    row += 4;
                                    continue;
                                }
                                for (int lane = 0; lane < 4; ++lane) {
                                    project_words(c, table.data(), grids[lane], heaps[lane]);
                                    emit(heaps[lane], row + lane);
                                }
                                row += 4;
                                continue;
                            }
                        }
                    }
                    if (wide && row + 8 <= limit) {
                        if (!scratch) {
                            scratch.reset(new double[8 * c.kc_dim]);
                            packed.resize(8*d);
                            batch.reserve(8);
                            for (int lane = 0; lane < 8; ++lane) batch.emplace_back(k);
                        }
                        for (std::size_t i = 0; i < d; ++i)
                            for (std::size_t lane = 0; lane < 8; ++lane)
                                packed[8*i+lane] = x[(row+lane)*d + i];
                        if (blocked_)
                            project_eight<true>(c, table.data(), packed.data(), scratch.get(), batch.data(), results);
                        else
                            project_eight<false>(c, table.data(), packed.data(), scratch.get(), batch.data(), results);
                        for (int lane = 0; lane < 8; ++lane)
                            read_row(results[lane], row + lane);
                        row += 8;
                        continue;
                    }
#endif
                    for (std::size_t i = 0; i < d; ++i)
                        for (std::size_t lane = 0; lane < 4; ++lane)
                            packed[4*i + lane] = x[(row+lane)*d + i];
                    const Index split = blocked_ ? c.kc_dim / 32 * 32 : 0;
                    if (buffered) {
                        if (!scratch) scratch.reset(new double[4 * c.kc_dim]);
                        project_four_buffered(c, table.data(), split, packed.data(), scratch.get(), heaps);
                    } else if (c.fan_in == 10) {
                        if (split)
                            project_four_range<10, 32>(c, table.data(), packed.data(), heaps, 0, split);
                        project_four_range<10, 1>(c, table.data(), packed.data(), heaps, split, c.kc_dim);
                    } else {
                        project_four_range<0, 1>(c, table.data(), packed.data(), heaps, 0, c.kc_dim);
                    }
                    for (std::size_t lane = 0; lane < 4; ++lane)
                        emit(heaps[lane], row + lane);
                    row += 4;
                }
            }
#endif
#ifdef MUSHROOMNET_AVX512BW
            // A short batch or the last partial group may still contain a pair.
            if constexpr (std::is_same_v<typename std::decay_t<decltype(table)>::value_type,
                                         std::uint16_t>) {
                if (simd && blocked_ && pair_shape(c) && row + 2 <= limit) {
                    alignas(64) std::int16_t grids[2][64] = {};
                    if (exact_grid(x + row*c.input_dim, c.input_dim, grids[0]) &&
                        exact_grid(x + (row+1)*c.input_dim, c.input_dim, grids[1])) {
                        Indices active[2];
                        project_pair(c, table.data(), grids, active);
                        read_row(active[0], row);
                        read_row(active[1], row + 1);
                        row += 2;
                    }
                }
            }
#endif
            if (row < limit) {
                Winners heap(c.top_k);
                Values scratch;
                if constexpr (std::is_same_v<Feature, float>)
                    scratch.resize(c.input_dim);
                for (; row < limit; ++row) {
                    const auto* input = x + row*c.input_dim;
                    if constexpr (std::is_same_v<Feature, float>) {
                        std::copy_n(input, c.input_dim, scratch.begin());
                        project(c, table.data(), scratch.data(), heap, blocked_, simd);
                    } else {
                        project(c, table.data(), input, heap, blocked_, simd);
                    }
                    emit(heap, row);
                }
            }
        }, wiring_);
    };
    // Async futures join during unwinding too, including a failed thread launch.
    std::vector<std::future<void>> jobs;
    for (std::size_t i = 1; i < workers; ++i)
        jobs.push_back(std::async(std::launch::async, work, i));
    work(0);
    for (auto& job : jobs) job.get();
}

template void MushroomBody::predict_batch_into(const double*, std::size_t, double*, Index, bool) const;
template void MushroomBody::predict_batch_into(const float*, std::size_t, double*, Index, bool) const;
template void MushroomBody::predict_batch_with_coverage_into(const double*, std::size_t, double*, double*, Index, bool) const;
template void MushroomBody::predict_batch_with_coverage_into(const float*, std::size_t, double*, double*, Index, bool) const;

}  // namespace mushroomnet
