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
void project_scalar(const Config& c, const Entry* table, const double* x, Winners& winners) {
    const Index n = c.kc_dim, fan = FixedFan ? FixedFan : c.fan_in;
    for (Index j = 0; j < n; ++j) {
        double score = 0;
        for (Index i = 0; i < fan; ++i)
            score += x[*table++];
        if (!std::isfinite(score))
            throw std::overflow_error("non-finite KC sum");
        winners.offer(score, j);
    }
}

template <typename Entry>
void project(const Config& c, const Entry* table, const double* x, Winners& winners) {
    // Let the compiler unroll the common fixed fan-in without reassociating sums.
    if (c.fan_in == 10)
        project_scalar<10>(c, table, x, winners);
    else
        project_scalar(c, table, x, winners);
}

#ifdef MUSHROOMNET_AVX2
// Each lane is a separate frame. The ordered additions for one KC are
// identical to the scalar kernel, including repeated input connections.
template <Index FixedFan = 0, typename Entry>
__attribute__((target("avx2")))
void project_four(const Config& c, const Entry* table, const double* packed,
                  std::array<Winners, 4>& winners) {
    const Index fan = FixedFan ? FixedFan : c.fan_in;
    auto cutoff = _mm256_set1_pd(-std::numeric_limits<double>::infinity());
    const auto max = _mm256_set1_pd(std::numeric_limits<double>::max());
    for (Index j = 0; j < c.kc_dim; ++j) {
        auto score = _mm256_setzero_pd();
        for (Index i = 0; i < fan; ++i)
            score = _mm256_add_pd(score, _mm256_loadu_pd(packed + std::size_t{4} * *table++));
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
    std::visit([&](const auto& t) { project(config_, t.data(), x.data(), winners); }, wiring_);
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
                    for (std::size_t i = 0; i < d; ++i)
                        for (std::size_t lane = 0; lane < 4; ++lane)
                            packed[4*i + lane] = x[(row+lane)*d + i];
                    if (c.fan_in == 10)
                        project_four<10>(c, table.data(), packed.data(), heaps);
                    else
                        project_four(c, table.data(), packed.data(), heaps);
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
                        project(c, table.data(), scratch.data(), heap);
                    } else {
                        project(c, table.data(), input, heap);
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
