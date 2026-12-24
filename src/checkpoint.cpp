#include "mushroomnet/mushroom_body.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mushroomnet {
namespace {
using U64 = std::uint64_t;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

void check(bool valid) {
    if (!valid) throw std::invalid_argument("invalid MushroomNet checkpoint");
}

// Fixed-width little endian fields. Never serialize C++ object layouts or pointers.
struct Writer {
    std::string data;
    void number(U64 v, unsigned width = 8) {
        for (unsigned i = 0; i < width; ++i)
            data.push_back(static_cast<char>(v >> (8*i)));
    }
    void real(double v) {
        U64 bits;
        std::memcpy(&bits, &v, sizeof(bits));
        number(bits);
    }
};

struct Reader {
    std::string_view data;
    std::string_view take(U64 n) {
        check(n <= data.size());
        auto part = data.substr(0, n);
        data.remove_prefix(n);
        return part;
    }
    U64 number(unsigned width = 8) {
        const auto part = take(width);
        U64 v = 0;
        for (unsigned i = 0; i < width; ++i)
            v |= U64{static_cast<unsigned char>(part[i])} << (8*i);
        return v;
    }
    double real() {
        const auto bits = number();
        double v;
        std::memcpy(&v, &bits, sizeof(v));
        check(std::isfinite(v));
        return v;
    }
    bool flag() {
        const auto v = number(1);
        check(v <= 1);
        return v != 0;
    }
};
}  // namespace

std::string MushroomBody::serialize() const {
    Writer out;
    out.data = "MNET";
    const auto& c = config_;
    const bool external = c.decay_mode != DecayMode::Writes;
    out.number(external ? 2 : 1, 4);
    for (auto v : {c.input_dim, c.kc_dim, c.fan_in, c.top_k, c.output_dim, c.seed, c.min_k})
        out.number(v, 4);
    out.number(static_cast<Index>(c.rule), 1);
    out.number(c.adaptive_k, 1);
    out.real(c.decay);
    out.number(samples_seen_);
    if (external) {
        out.number(static_cast<Index>(c.decay_mode), 1);
        out.number(elapsed_);
    }
    out.real(written_k_);
    if (blocked_) {
        for (auto v : wiring()) out.number(v, 2);
    } else std::visit([&](const auto& table) {
        for (auto v : table) out.number(v, sizeof(v));
    }, wiring_);
    // Keep the dense read cache too. Rebuilding it would change rounding and
    // timestamps in a discounted model with multiple overlapping groups.
    for (auto v : weights_) out.number(v, 1);
    for (auto v : counts_) out.number(v);
    for (auto v : discounted_counts_) out.real(v);
    for (auto v : last_write_) out.number(v);
    out.number(groups_.size());
    for (const auto& [name, group] : groups_) {
        out.number(name.size());
        out.data += name;
        out.number(group.writes);
        out.number(group.consolidated, 1);
        out.number(group.traces.size());
        std::vector<std::size_t> keys;
        keys.reserve(group.traces.size());
        for (const auto& entry : group.traces) keys.push_back(entry.first);
        std::sort(keys.begin(), keys.end());
        for (auto i : keys) {
            const auto& t = group.traces.at(i);
            out.number(i);
            if (c.rule == LearningRule::Count) out.number(t.count);
            if (c.rule == LearningRule::Decay) {
                out.real(t.mass);
                out.number(t.last);
            }
        }
    }
    return std::move(out.data);
}

MushroomBody MushroomBody::deserialize(std::string_view bytes) {
    Reader in{bytes};
    check(in.take(4) == "MNET");
    const auto version = in.number(4);
    if (version != 1 && version != 2) throw std::invalid_argument("unsupported checkpoint version");
    Config c;
    for (Index* p : {&c.input_dim, &c.kc_dim, &c.fan_in, &c.top_k, &c.output_dim, &c.seed, &c.min_k})
        *p = static_cast<Index>(in.number(4));
    const auto rule = in.number(1);
    check(rule <= static_cast<Index>(LearningRule::Decay));
    c.rule = static_cast<LearningRule>(rule);
    c.adaptive_k = in.flag();
    c.decay = in.real();
    const auto clock = in.number();
    U64 elapsed = 0;
    if (version == 2) {
        const auto mode = in.number(1);
        check(c.rule == LearningRule::Decay && (mode == 1 || mode == 2));
        c.decay_mode = static_cast<DecayMode>(mode);
        elapsed = in.number();
    }
    const auto written = in.real();
    check(c.min_k && written >= 0 && written <= double(clock)*c.top_k);
    const auto width = c.input_dim <= 65536 ? 2u : 4u;
    const U64 connections = U64{c.kc_dim} * c.fan_in;
    const U64 cells = U64{c.kc_dim} * c.output_dim;
    const unsigned cell_bytes = rule == 0 ? 1 : rule == 1 ? 8 : 16;
    // Bound both allocations by the actual bytes before allocating either.
    check(connections <= in.data.size() / width);
    check(cells <= (in.data.size() - connections * width) / cell_bytes);
    Indices wiring(connections);
    for (auto& id : wiring) id = static_cast<Index>(in.number(width));
    MushroomBody m(c, wiring);
    m.samples_seen_ = clock;
    m.elapsed_ = elapsed;
    m.written_k_ = written;
    for (auto& v : m.weights_) v = in.flag();
    for (auto& v : m.counts_) {
        v = in.number();
        check(v <= clock);
    }
    for (auto& v : m.discounted_counts_) {
        v = in.real();
        check(v >= 0 && v <= double(clock));
    }
    for (auto& v : m.last_write_) {
        v = in.number();
        check(v <= m.decay_ticks());
    }
    const auto groups = in.number();
    check(groups <= in.data.size()/25);
    U64 remaining = clock;
    for (U64 g = 0; g < groups; ++g) {
        const std::string name(in.take(in.number()));
        auto [it, inserted] = m.groups_.try_emplace(name);
        check(inserted);
        auto& group = it->second;
        group.writes = in.number();
        check(group.writes <= remaining);
        remaining -= group.writes;
        group.consolidated = in.flag();
        check(!name.empty() || !group.consolidated);
        if (group.consolidated && m.protected_.empty())
            m.protected_.resize(c.kc_dim);
        const auto count = in.number();
        check(count <= cells && count <= in.data.size()/8);
        for (U64 n = 0; n < count; ++n) {
            const auto id = in.number();
            check(id < cells);
            Trace trace;
            if (c.rule == LearningRule::Count) {
                trace.count = in.number();
                check(trace.count && trace.count <= clock);
            }
            if (c.rule == LearningRule::Decay) {
                trace.mass = in.real();
                trace.last = in.number();
                check(trace.mass > 0 && trace.mass <= double(clock) && trace.last <= m.decay_ticks());
            }
            check(group.traces.emplace(id, trace).second);
            if (group.consolidated) m.protected_[id % c.kc_dim] = 1;
        }
    }
    check(in.data.empty());
    return m;
}
}  // namespace mushroomnet
