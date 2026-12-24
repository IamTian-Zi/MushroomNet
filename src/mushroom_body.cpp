#include "mushroomnet/mushroom_body.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace mushroomnet {
namespace {

std::size_t checked_size(Index rows, Index cols, std::size_t item_size) {
    if (rows > std::numeric_limits<std::ptrdiff_t>::max() / item_size / cols)
        throw std::invalid_argument("array dimensions too large");
    return static_cast<std::size_t>(rows) * cols;
}

void normalize(Values& values) {
    const double total = std::accumulate(values.begin(), values.end(), 0.0);
    if (total > 0)
        for (double& value : values)
            value /= total;
}

}  // namespace

MushroomBody::MushroomBody(Config config) : MushroomBody(config, nullptr) {}

MushroomBody::MushroomBody(Config config, const Indices& wiring)
    : MushroomBody(config, &wiring) {}

MushroomBody::MushroomBody(Config c, const Indices* wiring) : config_(c) {
    if (!c.input_dim || !c.kc_dim || !c.fan_in || !c.output_dim ||
        !c.top_k || c.top_k > c.kc_dim)
        throw std::invalid_argument("dimensions must be positive and top_k <= kc_dim");
    if (c.min_k > c.top_k)
        throw std::invalid_argument("min_k cannot exceed top_k");
    if (!c.min_k)
        config_.min_k = c.top_k - c.top_k / 2;

    if (c.input_dim - 1 > std::numeric_limits<std::uint16_t>::max())
        wiring_.emplace<Indices>();
    if (!std::isfinite(c.decay) || c.decay < 0 || c.decay > 1)
        throw std::invalid_argument("decay must be in [0, 1]");
    if (c.decay_mode != DecayMode::Writes && (c.rule != LearningRule::Decay ||
        (c.decay_mode != DecayMode::Frames && c.decay_mode != DecayMode::Time)))
        throw std::invalid_argument("invalid decay mode for learning rule");
    const auto n_weights = checked_size(c.output_dim, c.kc_dim,
        c.rule == LearningRule::Binary ? 1 : sizeof(std::uint64_t));
    std::visit([&](auto& table) {
        using Entry = typename std::decay_t<decltype(table)>::value_type;
        const auto size = checked_size(c.kc_dim, c.fan_in, sizeof(Entry));
        if (wiring) {
            if (wiring->size() != size ||
                std::any_of(wiring->begin(), wiring->end(), [&](Index i) { return i >= c.input_dim; }))
                throw std::invalid_argument("invalid wiring size or input index");
            table.assign(wiring->begin(), wiring->end());
        } else {
            // model.js uses a 32-bit LCG and floor(random() * input_dim).
            std::uint32_t state = c.seed;
            table.resize(size);
            for (auto& entry : table) {
                state = 1664525u * state + 1013904223u;
                entry = static_cast<Entry>((std::uint64_t{state} * c.input_dim) >> 32);
            }
        }
    }, wiring_);
    if (block_projection(config_)) pack_projection();
    switch (c.rule) {
    case LearningRule::Binary:
        weights_.assign(n_weights, 1);
        break;
    case LearningRule::Count:
        counts_.resize(n_weights);
        break;
    case LearningRule::Decay:
        discounted_counts_.resize(n_weights);
        last_write_.resize(n_weights);
        break;
    default:
        throw std::invalid_argument("unknown learning rule");
    }
}

Index MushroomBody::select_k(const Indices& candidates) const {
    // Coverage of the strongest channel. Repeated votes at one KC contribute at
    // most one unit, and a weak discounted trace contributes only its current mass.
    double best = 0;
    for (std::size_t ch = 0; ch < config_.output_dim; ++ch) {
        const auto offset = ch * config_.kc_dim;
        double hits = 0;
        for (Index id : candidates) {
            const auto i = offset + id;
            switch (config_.rule) {
            case LearningRule::Binary: hits += weights_[i] == 0; break;
            case LearningRule::Count: hits += counts_[i] != 0; break;
            case LearningRule::Decay: hits += std::min(1.0, discounted(i, decay_ticks())); break;
            }
        }
        best = std::max(best, hits);
    }
    const auto span = config_.top_k - config_.min_k;
    return config_.top_k - static_cast<Index>(std::round(span * best / config_.top_k));
}

void MushroomBody::validate_active(const Indices& active) const {
    const auto lower = config_.adaptive_k ? config_.min_k : config_.top_k;
    if (active.size() < lower || active.size() > config_.top_k)
        throw std::invalid_argument("active count outside configured K range");
    auto sorted = active;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.back() >= config_.kc_dim ||
        std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument("invalid or duplicate KC index");
}

double MushroomBody::discounted(std::size_t index, std::uint64_t now) const {
    const double value = discounted_counts_[index];
    if (!protected_.empty() && protected_[index % config_.kc_dim])
        return value;
    return age_mass(value, now - last_write_[index]);
}

double MushroomBody::age_mass(double value, std::uint64_t age) const {
    if (!age || !value || config_.decay == 1)
        return value;
    double units = static_cast<double>(age);
    if (config_.decay_mode == DecayMode::Time) units /= 1e9;
    return value * std::pow(config_.decay, units);
}

void MushroomBody::advance_decay(std::uint64_t ticks) {
    if (config_.decay_mode == DecayMode::Writes)
        throw std::invalid_argument("only external decay clocks can be advanced");
    if (ticks > std::numeric_limits<std::uint64_t>::max() - elapsed_)
        throw std::overflow_error("decay clock exhausted");
    if (ticks) {
        elapsed_ += ticks;
        ++revision_;  // Invalidate device mirrors even when there was no write.
    }
}

void MushroomBody::remember(const Indices& active, Index label, const std::string& group) {
    validate_active(active);
    write_selected(active, label, group);
}

void MushroomBody::write_selected(const Indices& active, Index label, const std::string& group) {
    if (label >= config_.output_dim)
        throw std::invalid_argument("label outside output range");
    if (samples_seen_ == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("write counter exhausted");
    const auto offset = std::size_t{label} * config_.kc_dim;
    Group* layer = nullptr;
    if (!group.empty() || !groups_.empty()) {
        if (groups_.empty() && samples_seen_)
            track_existing();
        layer = &groups_[group];
        ++layer->writes;
    }
    ++samples_seen_;
    ++revision_;
    written_k_ += active.size();
    for (Index j : active) {
        const auto index = offset + j;
        if (layer) {
            auto& trace = layer->traces[index];
            if (config_.rule == LearningRule::Decay) {
                if (!layer->consolidated)
                    trace.mass = age_mass(trace.mass, decay_ticks() - trace.last);
                trace.mass += 1;
                trace.last = decay_ticks();
            } else if (config_.rule == LearningRule::Count) {
                ++trace.count;
            }
            // Hidden writes still live in their own layer and age normally.
            if (protected_kc(j) && !layer->consolidated)
                continue;
            if (layer->consolidated && !protected_kc(j)) {
                // A new KC in a protected group displaces ordinary evidence.
                protected_[j] = 1;
                for (std::size_t i = j; i < std::size_t{config_.kc_dim} * config_.output_dim;
                     i += config_.kc_dim) {
                    if (!weights_.empty()) weights_[i] = 1;
                    if (!counts_.empty()) counts_[i] = 0;
                    if (!discounted_counts_.empty()) discounted_counts_[i] = 0;
                }
            }
        }
        switch (config_.rule) {
        case LearningRule::Binary:
            weights_[index] = 0;
            break;
        case LearningRule::Count:
            ++counts_[index];
            break;
        case LearningRule::Decay:
            discounted_counts_[index] = discounted(index, decay_ticks()) + 1.0;
            last_write_[index] = decay_ticks();
            break;
        }
    }
}

Values MushroomBody::read_evidence(const Indices& active) const {
    validate_active(active);
    return read_selected(active, false);
}

Values MushroomBody::read_selected(const Indices& active, bool normalized, Values* coverage) const {
    Values result(config_.output_dim);
    if (coverage)
        coverage->resize(result.size());
    for (std::size_t ch = 0; ch < result.size(); ++ch) {
        const auto offset = ch * config_.kc_dim;
        double sum = 0, hits = 0;
        switch (config_.rule) {
        case LearningRule::Binary:
            for (Index j : active)
                sum += weights_[offset + j];
            result[ch] = 1.0 - sum / active.size();
            hits = active.size() - sum;
            break;
        case LearningRule::Count:
            for (Index j : active) {
                const auto count = counts_[offset + j];
                sum += static_cast<double>(count);
                if (coverage)
                    hits += count != 0;
            }
            result[ch] = sum / active.size();
            break;
        case LearningRule::Decay:
            for (Index j : active) {
                const auto value = discounted(offset + j, decay_ticks());
                sum += value;
                if (coverage)
                    hits += std::min(1.0, value);
            }
            result[ch] = sum / active.size();
            break;
        }
        if (coverage)
            (*coverage)[ch] = hits / active.size();
    }
    if (normalized && config_.rule != LearningRule::Binary)
        normalize(result);
    return result;
}

Values MushroomBody::read_memory(const Indices& active) const {
    validate_active(active);
    return read_selected(active, true);
}

void MushroomBody::learn(const Values& x, Index label, const std::string& group) {
    write_selected(encode(x), label, group);
}
Values MushroomBody::predict(const Values& x) const { return read_selected(encode(x), true); }

ForwardState::ForwardState(std::shared_ptr<MushroomBody> model, const Values& x)
    : model_(std::move(model)) {
    if (!model_)
        throw std::invalid_argument("forward requires a model");
    active_ = model_->encode(x);
    capture();
}

ForwardState::ForwardState(std::shared_ptr<MushroomBody> model, Indices candidates, Projected)
    : model_(std::move(model)), active_(std::move(candidates)) {
    if (!model_ || active_.size() != model_->config().top_k)
        throw std::invalid_argument("expected exactly top_k candidates");
    model_->validate_active(active_);
    model_->adapt(active_);
    capture();
}

void ForwardState::capture() {
    // Binary scores already measure coverage. Capture capped counts in the same
    // pass as raw evidence so a later write cannot change this frame's decision.
    const bool binary = model_->config().rule == LearningRule::Binary;
    output_ = model_->read_selected(active_, false, binary ? nullptr : &coverage_);
    if (!binary) {
        evidence_ = output_;
        normalize(output_);
    }
}

void MushroomBody::reset_synapses() {
    std::fill(weights_.begin(), weights_.end(), 1);
    std::fill(counts_.begin(), counts_.end(), 0);
    std::fill(discounted_counts_.begin(), discounted_counts_.end(), 0.0);
    std::fill(last_write_.begin(), last_write_.end(), 0);
}

void MushroomBody::clear_memory() {
    ++revision_;
    reset_synapses();
    groups_.clear();
    protected_ = {};
    samples_seen_ = 0;
    elapsed_ = 0;
    written_k_ = 0;
}

// The first tagged write also preserves earlier untagged synapses. No images,
// training order or per-frame lists of KC indices are retained.
void MushroomBody::track_existing() {
    Group original;
    const auto size = std::size_t{config_.kc_dim} * config_.output_dim;
    for (std::size_t i = 0; i < size; ++i) {
        if (config_.rule == LearningRule::Binary && !weights_[i])
            original.traces.emplace(i, Trace{});
        if (config_.rule == LearningRule::Count && counts_[i])
            original.traces[i].count = counts_[i];
        if (config_.rule == LearningRule::Decay && discounted_counts_[i] > 0)
            original.traces[i] = Trace{0, discounted_counts_[i], last_write_[i]};
    }
    if (!original.traces.empty())
        groups_.emplace("", std::move(original));
}

void MushroomBody::rebuild() {
    ++revision_;
    reset_synapses();
    protected_.clear();
    for (const auto& [name, layer] : groups_) {
        if (!layer.consolidated)
            continue;
        if (protected_.empty())
            protected_.resize(config_.kc_dim);
        for (const auto& entry : layer.traces)
            protected_[entry.first % config_.kc_dim] = 1;
    }
    for (const auto& [name, layer] : groups_) {
        for (const auto& [i, trace] : layer.traces) {
            if (protected_kc(i % config_.kc_dim) && !layer.consolidated)
                continue;
            switch (config_.rule) {
            case LearningRule::Binary: weights_[i] = 0; break;
            case LearningRule::Count: counts_[i] += trace.count; break;
            case LearningRule::Decay:
                discounted_counts_[i] += layer.consolidated ? trace.mass :
                    age_mass(trace.mass, decay_ticks() - trace.last);
                last_write_[i] = decay_ticks();
                break;
            }
        }
    }
}

void MushroomBody::set_consolidated(const std::string& group, bool enabled) {
    auto it = groups_.find(group);
    if (group.empty() || it == groups_.end())
        throw std::invalid_argument("unknown memory group");
    auto& layer = it->second;
    if (layer.consolidated == enabled)
        return;
    if (config_.rule == LearningRule::Decay) {
        for (auto pos = layer.traces.begin(); pos != layer.traces.end();) {
            auto& trace = pos->second;
            if (enabled)
                trace.mass = age_mass(trace.mass, decay_ticks() - trace.last);
            trace.last = decay_ticks();
            // An expired trace must never block a fresh association.
            if (trace.mass == 0)
                pos = layer.traces.erase(pos);
            else
                ++pos;
        }
    }
    layer.consolidated = enabled;
    rebuild();
}

void MushroomBody::consolidate(const std::string& group) { set_consolidated(group, true); }
void MushroomBody::release(const std::string& group) { set_consolidated(group, false); }

std::uint64_t MushroomBody::forget(const std::string& group) {
    auto it = groups_.find(group);
    if (group.empty() || it == groups_.end())
        throw std::invalid_argument("unknown memory group");
    const auto writes = it->second.writes;
    groups_.erase(it);
    rebuild();
    if (groups_.size() == 1 && groups_.begin()->first.empty())
        groups_.clear();  // Only ordinary writes remain. Return to the dense fast path.
    return writes;
}

std::map<std::string, MushroomBody::GroupInfo> MushroomBody::groups() const {
    std::map<std::string, GroupInfo> result;
    for (const auto& [name, layer] : groups_)
        if (!name.empty())
            result.emplace(name, GroupInfo{layer.writes, layer.traces.size(), layer.consolidated});
    return result;
}

std::size_t MushroomBody::group_bytes() const {
    // Payload only, excluding allocator and container bookkeeping.
    std::size_t bytes = protected_.size();
    for (const auto& [name, layer] : groups_)
        bytes += layer.traces.size() * (sizeof(std::size_t) + sizeof(Trace));
    return bytes;
}

Indices MushroomBody::wiring() const {
    if (!blocked_)
        return std::visit([](const auto& table) { return Indices(table.begin(), table.end()); }, wiring_);
    const auto& table = std::get<std::vector<std::uint16_t>>(wiring_);
    Indices rows(table.size());
    std::size_t base = 0;
    for (; base + 320 <= table.size(); base += 320)
        for (unsigned i = 0; i < 32; ++i)
            for (unsigned j = 0; j < 10; ++j)
                rows[base + i*10 + j] = table[base + j*32 + i];
    std::copy(table.begin() + base, table.end(), rows.begin() + base);
    return rows;
}

void MushroomBody::pack_projection() {
    auto& table = std::get<std::vector<std::uint16_t>>(wiring_);
    std::uint16_t block[320];
    for (std::size_t base = 0; base + 320 <= table.size(); base += 320) {
        for (unsigned i = 0; i < 32; ++i)
            for (unsigned j = 0; j < 10; ++j)
                block[j*32 + i] = table[base + i*10 + j];
        std::copy_n(block, 320, table.data() + base);
    }
    blocked_ = true;
}

const std::vector<std::uint8_t>& MushroomBody::weights() const {
    if (config_.rule != LearningRule::Binary)
        throw std::logic_error("binary weights require binary memory");
    return weights_;
}

const std::vector<std::uint64_t>& MushroomBody::counts() const {
    if (config_.rule != LearningRule::Count)
        throw std::logic_error("integer counts require count memory");
    return counts_;
}

Values MushroomBody::decayed_weights() const {
    if (config_.rule != LearningRule::Decay)
        throw std::logic_error("decayed weights require decay memory");
    Values result(discounted_counts_.size());
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = discounted(i, decay_ticks());
    return result;
}

Values MushroomBody::occupancy() const {
    Values result(config_.output_dim);
    for (std::size_t ch = 0; ch < result.size(); ++ch) {
        const auto offset = ch * config_.kc_dim;
        std::size_t used = 0;
        for (Index j = 0; j < config_.kc_dim; ++j) {
            const auto i = offset + j;
            switch (config_.rule) {
            case LearningRule::Binary: used += weights_[i] == 0; break;
            case LearningRule::Count: used += counts_[i] != 0; break;
            case LearningRule::Decay: used += discounted(i, decay_ticks()) > 0; break;
            }
        }
        result[ch] = static_cast<double>(used) / config_.kc_dim;
    }
    return result;
}

Values MushroomBody::saturation() const {
    if (config_.rule != LearningRule::Binary)
        throw std::logic_error("saturation is defined only for binary memory");
    return occupancy();
}

std::size_t MushroomBody::storage_bytes() const {
    const auto bytes = weights_.size() + counts_.size() * sizeof(std::uint64_t)
        + discounted_counts_.size() * sizeof(double) + last_write_.size() * sizeof(std::uint64_t);
    return bytes + group_bytes() + std::visit([](const auto& table) {
        return table.size() * sizeof(table.front());
    }, wiring_);
}

}  // namespace mushroomnet
