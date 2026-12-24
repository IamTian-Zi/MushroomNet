#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace mushroomnet {

using Index = std::uint32_t;
using Indices = std::vector<Index>;
using Values = std::vector<double>;

enum class LearningRule { Binary, Count, Decay };
enum class DecayMode { Writes, Frames, Time };

struct Config {
    Index input_dim = 750;
    Index kc_dim = 5000;
    Index fan_in = 10;
    Index top_k = 50;
    Index output_dim = 2;
    Index seed = 123;
    LearningRule rule = LearningRule::Binary;
    double decay = 0.95;
    bool adaptive_k = true;
    Index min_k = 0;  // 0 selects ceil(top_k / 2).
    DecayMode decay_mode = DecayMode::Writes;
};

class MushroomBody {
public:
    explicit MushroomBody(Config config = {});
    // Row-major (kc_dim, fan_in). Repeated input indices are allowed.
    MushroomBody(Config config, const Indices& wiring);

    Indices encode(const Values& x) const;
    Values predict(const Values& x) const;
    // Flat row-major input and output. Do not mutate the model during inference.
    Values predict_batch(const Values& x, Index threads = 0, bool simd = true) const;
    // Non-overlapping buffers of rows * input_dim floats or doubles and
    // rows * output_dim doubles. Both input types accumulate in double.
    template <typename Feature>
    void predict_batch_into(const Feature* x, std::size_t rows, double* output,
                            Index threads = 0, bool simd = true) const;
    // Optional disjoint coverage buffer, same shape as output. One projection per row.
    template <typename Feature>
    void predict_batch_with_coverage_into(const Feature* x, std::size_t rows, double* output,
                                          double* coverage, Index threads = 0, bool simd = true) const;
    static bool simd_available();
    std::string serialize() const;
    static MushroomBody deserialize(std::string_view bytes);
    void learn(const Values& x, Index label, const std::string& group = {});
    // Groups are supplied only at write time. Reads never need a context label.
    void consolidate(const std::string& group);
    void release(const std::string& group);
    std::uint64_t forget(const std::string& group);
    struct GroupInfo {
        std::uint64_t writes;
        std::size_t synapses;
        bool consolidated;
    };
    std::map<std::string, GroupInfo> groups() const;
    std::size_t group_bytes() const;
    void clear_memory();
    void set_adaptive_k(bool enabled) { config_.adaptive_k = enabled; }

    // For callers that already have a valid set of distinct KC indices.
    Values read_memory(const Indices& active) const;
    Values read_evidence(const Indices& active) const;
    void remember(const Indices& active, Index label, const std::string& group = {});

    const Config& config() const { return config_; }
    // Each accessor is specific to one rule. Decayed weights are evaluated at read time.
    const std::vector<std::uint8_t>& weights() const;
    const std::vector<std::uint64_t>& counts() const;
    Values decayed_weights() const;
    Indices wiring() const;
    std::uint64_t samples_seen() const { return samples_seen_; }
    // External ticks are input frames or nanoseconds. Snapshot reads never advance time.
    std::uint64_t decay_ticks() const {
        return config_.decay_mode == DecayMode::Writes ? samples_seen_ : elapsed_;
    }
    void advance_decay(std::uint64_t ticks);
    // Process-local invalidation token for device-side inference snapshots.
    std::uint64_t revision() const { return revision_; }
    double mean_write_k() const { return samples_seen_ ? written_k_ / samples_seen_ : 0; }
    Values saturation() const;
    Values occupancy() const;
    std::size_t storage_bytes() const;

private:
    friend class ForwardState;
    MushroomBody(Config config, const Indices* wiring);
    void validate_active(const Indices& active) const;
    Index select_k(const Indices& candidates) const;
    void adapt(Indices& candidates) const;
    // Internally, complete blocks may be stored by input slot, then KC.
    // Public wiring and checkpoint order are always row-major.
    static bool block_projection(const Config& config);
    void pack_projection();
    void write_selected(const Indices& active, Index label, const std::string& group);
    Values read_selected(const Indices& active, bool normalized, Values* coverage = nullptr) const;
    double discounted(std::size_t index, std::uint64_t now) const;
    struct Trace {
        std::uint64_t count = 0;
        double mass = 0;
        std::uint64_t last = 0;
    };
    struct Group {
        std::unordered_map<std::size_t, Trace> traces;
        std::uint64_t writes = 0;
        bool consolidated = false;
    };
    void track_existing();
    void set_consolidated(const std::string& group, bool enabled);
    void reset_synapses();
    void rebuild();
    bool protected_kc(Index kc) const { return !protected_.empty() && protected_[kc]; }
    double age_mass(double value, std::uint64_t age) const;
    // Created lazily. The empty key represents ordinary, untagged writes.
    std::map<std::string, Group> groups_;
    std::vector<std::uint8_t> protected_;

    Config config_;
    bool blocked_ = false;
    std::variant<std::vector<std::uint16_t>, Indices> wiring_;
    std::vector<std::uint8_t> weights_;
    std::vector<std::uint64_t> counts_;
    Values discounted_counts_;
    std::vector<std::uint64_t> last_write_;
    std::uint64_t samples_seen_ = 0;
    std::uint64_t elapsed_ = 0;
    std::uint64_t revision_ = 0;
    double written_k_ = 0;
};

// A frame keeps its originating model alive, but never borrows the input buffer.
class ForwardState {
public:
    ForwardState(std::shared_ptr<MushroomBody> model, const Values& x);
    // Ordered, untrimmed projection winners from an external device.
    struct Projected {};
    ForwardState(std::shared_ptr<MushroomBody> model, Indices candidates, Projected);

    const Indices& active() const { return active_; }
    const Values& output() const { return output_; }
    const Values& evidence() const { return evidence_.empty() ? output_ : evidence_; }
    const Values& coverage() const { return coverage_.empty() ? output_ : coverage_; }
    // A subsequent mode change cannot alter the selection captured at forward time.
    Values read() const { return model_->read_selected(active_, true); }
    Values read_evidence() const { return model_->read_selected(active_, false); }
    void learn(Index label, const std::string& group = {}) {
        model_->write_selected(active_, label, group);
    }

private:
    void capture();
    std::shared_ptr<MushroomBody> model_;
    Indices active_;
    Values output_;
    Values evidence_;
    Values coverage_;
};

}  // namespace mushroomnet
