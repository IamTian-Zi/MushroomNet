#include "mushroomnet/mushroom_body.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <limits>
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

#ifdef MUSHROOMNET_AVX512BW
// Find the exact Kth score in a tile of complete vectors. Early termination is
// safe because the count only increases. Equal scores still enter in ID order.
__attribute__((target("avx512f,avx512bw,popcnt")))
short kth_word(const std::int16_t* scores, Index n, Index k) {
    int low = -20480, high = 20480;
    while (low < high) {
        const int mid = low + (high - low + 1) / 2;
        const auto threshold = _mm512_set1_epi16(static_cast<short>(mid));
        Index count = 0;
        for (Index i = 0; i < n && count < k; i += 32) {
            const auto v = _mm512_load_si512(scores + i);
            count += __builtin_popcount(_mm512_cmpge_epi16_mask(v, threshold));
        }
        if (count >= k) low = mid;
        else high = mid - 1;
    }
    return static_cast<short>(low);
}

// Sparse matrix-vector product. Two registers hold the entire input, and each
// table load supplies the next connection for 32 separate Kenyon cells.
__attribute__((target("avx512f,avx512bw,popcnt")))
void project_words(const Config& c, const std::uint16_t* table,
                   const std::int16_t* x, Winners& winners) {
    const auto lo = _mm512_loadu_si512(x);
    const auto hi = _mm512_loadu_si512(x + 32);
    const Index end = c.kc_dim / 32 * 32;
    constexpr Index tile = 8192;
    alignas(64) std::int16_t scores[tile];
    for (Index base = 0; base < end; ) {
        const Index n = std::min(tile, end - base);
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
        const double floor = c.top_k < n ? kth_word(scores, n, c.top_k) - 1 : -32768;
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
template <Index FixedFan, Index Stride, typename Entry>
__attribute__((target("avx2")))
void project_four_range(const Config& c, const Entry* table, const double* packed,
                        std::array<Winners, 4>& winners, Index first, Index end) {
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
    const auto requested = threads ? threads : std::max<std::size_t>(1, rows / 32);
    const auto workers = std::min<std::size_t>({blocks, hardware, requested});
    auto work = [&](std::size_t worker) {
        const auto first = (blocks / workers) * worker + std::min(worker, blocks % workers);
        const auto end = first + blocks / workers + (worker < blocks % workers);
        Indices ids;
        auto emit = [&](Winners& winners, std::size_t row) {
            winners.finish(ids);
            adapt(ids);
            const auto scores = read_selected(ids, true);
            std::copy(scores.begin(), scores.end(), output + row * c.output_dim);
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
                for (; row + 4 <= limit; row += 4) {
#ifdef MUSHROOMNET_AVX512BW
                    if constexpr (std::is_same_v<typename std::decay_t<decltype(table)>::value_type,
                                                 std::uint16_t>) {
                        if (blocked_) {
                            alignas(64) std::int16_t grids[4][64] = {};
                            int ready = 0;
                            while (ready < 4 && exact_grid(x + (row+ready)*d, c.input_dim, grids[ready]))
                                ++ready;
                            if (ready == 4) {
                                for (int lane = 0; lane < 4; ++lane) {
                                    project_words(c, table.data(), grids[lane], heaps[lane]);
                                    emit(heaps[lane], row + lane);
                                }
                                continue;
                            }
                        }
                    }
#endif
                    for (std::size_t i = 0; i < d; ++i)
                        for (std::size_t lane = 0; lane < 4; ++lane)
                            packed[4*i + lane] = x[(row+lane)*d + i];
                    const Index split = blocked_ ? c.kc_dim / 32 * 32 : 0;
                    if (split)
                        project_four_range<10, 32>(c, table.data(), packed.data(), heaps, 0, split);
                    if (c.fan_in == 10)
                        project_four_range<10, 1>(c, table.data(), packed.data(), heaps, split, c.kc_dim);
                    else
                        project_four_range<0, 1>(c, table.data(), packed.data(), heaps, 0, c.kc_dim);
                    for (std::size_t lane = 0; lane < 4; ++lane)
                        emit(heaps[lane], row + lane);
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

}  // namespace mushroomnet
