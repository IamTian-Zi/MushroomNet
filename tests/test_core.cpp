#include "mushroomnet/mushroom_body.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace mushroomnet;

// Keep checks enabled in release builds.
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

template <class F>
void invalid(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}

void memory_test() {
    Config c{8, 8, 1, 3, 2};
    c.adaptive_k = false;
    MushroomBody model(c, Indices{0, 1, 2, 3, 4, 5, 6, 7});
    const Indices left{0, 2, 5}, right{1, 3, 6}, query{0, 2, 6};
    CHECK(model.read_memory(query) == Values({0, 0}));
    model.remember(left, 0);
    CHECK(model.weights() == std::vector<std::uint8_t>({
        0, 1, 0, 1, 1, 0, 1, 1,  1, 1, 1, 1, 1, 1, 1, 1}));
    model.remember(right, 1);
    const auto snapshot = model.weights();
    const auto scores = model.read_memory(query);
    CHECK(std::abs(scores[0] - 2.0 / 3) < 1e-15);
    CHECK(std::abs(scores[1] - 1.0 / 3) < 1e-15);
    model.remember(left, 0);
    CHECK(model.read_memory(query) == scores);
    CHECK(model.predict({3, 0, 2, 0, 0, 0, 1, 0}) == scores);
    CHECK(model.saturation() == Values({0.375, 0.375}));
    invalid([&] { model.remember({4, 5, 8}, 0); });
    invalid([&] { model.remember({4, 4, 5}, 0); });
    invalid([&] { model.remember(right, 2); });
    invalid([&] { model.read_memory({}); });
    CHECK(model.weights() == snapshot && model.samples_seen() == 3);
    model.clear_memory();
    CHECK(model.samples_seen() == 0 && model.weights() == std::vector<std::uint8_t>(16, 1));
}

void forward_test() {
    const Config config{4, 4, 1, 2, 2};
    auto model = std::make_shared<MushroomBody>(config, Indices{0, 1, 2, 3});
    invalid([] { ForwardState bad(nullptr, {}); });
    ForwardState first(model, {0, 2, 0, 1});
    ForwardState second(model, {0, 0, 2, 1});
    CHECK(first.active() == Indices({1, 3}));
    CHECK(first.output() == Values({0, 0}));
    CHECK(model->samples_seen() == 0);
    second.learn(1);
    CHECK(first.read() == Values({0, .5}));
    invalid([&] { first.learn(2); });
    first.learn(0);
    CHECK(model->samples_seen() == 2);
    CHECK(first.read() == Values({1, .5}));
    CHECK(first.coverage() == Values({0, 0}));
    CHECK(first.output() == Values({0, 0}));
    CHECK(second.read() == Values({.5, 1}));
    model->clear_memory();
    model.reset();
    CHECK(second.read() == Values({0, 0}));
    first.learn(1);
    CHECK(second.read() == Values({0, .5}));
}

void rule_test() {
    Config c{4, 4, 1, 2, 2, 123, LearningRule::Count};
    c.adaptive_k = false;  // This reference matrix assumes exactly two writes per frame.
    const Indices table{0, 1, 2, 3};
    MushroomBody count(c, table);
    count.remember({0, 1}, 0);
    count.remember({0, 1}, 0);
    count.remember({1, 2}, 1);
    CHECK(count.counts()[1] == 2);
    CHECK(count.read_evidence({0, 1}) == Values({2, .5}));
    CHECK(count.read_memory({0, 1}) == Values({.8, .2}));
    CHECK(count.occupancy() == Values({.5, .5}));
    CHECK(count.storage_bytes() == 72);
    ForwardState partial(std::make_shared<MushroomBody>(count), {2, 0, 1, 0});
    CHECK(partial.coverage() == Values({.5, .5}));
    CHECK(partial.evidence() == Values({1, .5}));
    c.rule = LearningRule::Decay;
    c.decay = .5;
    auto decay = std::make_shared<MushroomBody>(c, table);
    decay->remember({0, 1}, 0);
    ForwardState state(decay, {1, 1, 0, 0});
    decay->remember({2, 3}, 1);
    CHECK(state.read_evidence() == Values({.5, 0}));
    CHECK(state.coverage() == Values({1, 0}));
    CHECK(ForwardState(decay, {1, 1, 0, 0}).coverage() == Values({.5, 0}));
    CHECK(state.evidence() == Values({1, 0}));
    state.learn(1);
    CHECK(state.read() == Values({.2, .8}));
    CHECK(decay->decayed_weights() == Values({.25, .25, 0, 0, 1, 1, .5, .5}));
    CHECK(decay->storage_bytes() == 136);
    decay->clear_memory();
    CHECK(state.read() == Values({0, 0}));
    c.decay = std::numeric_limits<double>::quiet_NaN();
    invalid([&] { MushroomBody bad(c); });
}

void adaptive_test() {
    Config c{8, 8, 1, 4, 2};
    auto model = std::make_shared<MushroomBody>(c, Indices{0, 1, 2, 3, 4, 5, 6, 7});
    CHECK(model->config().adaptive_k && model->config().min_k == 2);
    Values x{4, 3, 2, 1, 0, 0, 0, 0};
    CHECK(model->encode(x).size() == 4);
    model->learn(x, 0);
    ForwardState saved(model, x);
    CHECK(saved.active() == Indices({0, 1}));
    CHECK(model->encode({4, 3, 0, 0, 2, 1, 0, 0}) == Indices({0, 1, 4}));
    invalid([&] { model->read_memory({1}); });
    model->set_adaptive_k(false);
    CHECK(model->encode(x).size() == 4);
    invalid([&] { model->remember({0, 1}, 1); });
    saved.learn(1);
    CHECK(saved.read() == Values({1, 1}));
    CHECK(model->predict(x) == Values({1, .5}));
    CHECK(model->mean_write_k() == 3);
    c.min_k = 5;
    invalid([&] { MushroomBody bad(c); });
}

void projection_test() {
    const Config c{3, 5, 2, 3, 3};
    const Indices table{0, 0, 0, 1, 1, 2, 2, 2, 2, 1};
    MushroomBody model(c, table);
    CHECK(model.wiring() == table);
    CHECK(model.encode({-1, -1, -1}) == Indices({0, 1, 2}));
    CHECK(model.encode({1, 2, 3}) == Indices({3, 2, 4}));
    model.learn({1, 2, 3}, 2);
    CHECK(model.predict({1, 2, 3}) == Values({0, 0, 1}));
    CHECK(model.storage_bytes() == 35);
    invalid([&] { model.encode({1}); });
    invalid([&] { model.learn({0, 1, std::numeric_limits<double>::infinity()}, 0); });
    invalid([&] { MushroomBody bad(c, Indices{0}); });
    invalid([&] { MushroomBody bad(c, Indices(10, 3)); });
    invalid([] { MushroomBody bad(Config{2, 1, 1, 2, 1}); });
    invalid([] { MushroomBody bad(Config{2, 1, 0, 1, 1}); });

    MushroomBody wide({65537, 2, 1, 2, 1}, Indices{0, 65536});
    Values x(65537);
    x.back() = 1;
    CHECK(wide.encode(x) == Indices({1, 0}));
    CHECK(wide.storage_bytes() == 10);
    MushroomBody original;
    CHECK(original.storage_bytes() == 110000);
    CHECK(original.wiring() == MushroomBody().wiring());
}

void group_test() {
    Config c{4, 4, 1, 2, 2};
    c.adaptive_k = false;
    const Indices table{0, 1, 2, 3};
    for (auto rule : {LearningRule::Binary, LearningRule::Count, LearningRule::Decay}) {
        c.rule = rule;
        c.decay = 0.5;
        auto m = std::make_shared<MushroomBody>(c, table);
        ForwardState saved(m, {1, 1, 0, 0});
        m->remember({0, 1}, 0, "A");
        m->consolidate("A");
        m->learn({1, 1, 0, 0}, 1, "B");
        CHECK(saved.read() == Values({1, 0}));
        CHECK(saved.output() == Values({0, 0}));
        m->release("A");
        CHECK(saved.read_evidence() == Values({1, 1}));
        m->consolidate("B");
        CHECK(saved.read() == Values({0, 1}));
        CHECK(m->forget("B") == 1);
        CHECK(saved.read() == Values({1, 0}));
        CHECK(m->samples_seen() == 2);
        invalid([&] { m->forget("B"); });
        invalid([&] { m->consolidate(""); });
        m->clear_memory();
        CHECK(m->groups().empty() && m->group_bytes() == 0);
        saved.learn(1, "C");
        CHECK(saved.read() == Values({0, 1}));
    }
}

void batch_test() {
    Config c{4, 4, 1, 2, 2};
    MushroomBody m(c, Indices{0, 1, 2, 3});
    m.learn({3, 2, 1, 0}, 0);
    m.learn({0, 1, 2, 3}, 1);
    Values input, expected;
    for (int i = 0; i < 19; ++i) {
        Values row{double(i % 5), double(i % 4), double(i % 3), double(i % 2)};
        input.insert(input.end(), row.begin(), row.end());
        auto scores = m.predict(row);
        expected.insert(expected.end(), scores.begin(), scores.end());
    }
    CHECK(m.predict_batch(input, 4) == expected);
    CHECK(m.predict_batch(input, 3, false) == expected);
    Values scores(expected.size()), coverage(expected.size());
    m.predict_batch_with_coverage_into(input.data(), 19, scores.data(), coverage.data(), 3);
    CHECK(scores == expected);
    CHECK(coverage == expected);
    CHECK(m.predict_batch({}).empty());
    CHECK(m.samples_seen() == 2);
    invalid([&] { m.predict_batch({1.0}); });
    invalid([&] { m.predict_batch_into<double>(nullptr, 1, nullptr); });
    input.back() = std::numeric_limits<double>::infinity();
    invalid([&] { m.predict_batch(input, 2); });
}

void checkpoint_test() {
    Config c{4, 4, 1, 2, 2};
    const Indices wiring{0, 3, 2, 1};
    for (auto rule : {LearningRule::Binary, LearningRule::Count, LearningRule::Decay}) {
        c.rule = rule;
        MushroomBody m(c, wiring);
        m.learn({2, 1, 0, 0}, 0, "A");
        m.consolidate("A");
        m.learn({2, 0, 1, 0}, 1, "B");
        auto bytes = m.serialize();
        auto restored = MushroomBody::deserialize(bytes);
        CHECK(restored.serialize() == bytes);
        CHECK(restored.wiring() == wiring);
        restored.release("A");
        m.release("A");
        restored.learn({3, 0, 1, 0}, 1);
        m.learn({3, 0, 1, 0}, 1);
        CHECK(restored.serialize() == m.serialize());
        invalid([&] { MushroomBody::deserialize(bytes + "x"); });
        for (std::size_t size = 0; size < bytes.size(); ++size)
            invalid([&] { MushroomBody::deserialize(bytes.substr(0, size)); });
        bytes[4] = 2;
        invalid([&] { MushroomBody::deserialize(bytes); });
    }
}

// Observe the actual batch winner order through the public readout. Channel b
// records every KC whose ID has bit b set. Subtracting the bit counts for
// prefixes K and K-1 recovers the exact ID at rank K, including tied scores.
void batch_order_test() {
    // Four grid rows, two groups of eight including ordinary floating-point
    // rows, then four and two rows exercise the different SIMD tails.
    constexpr Index rows = 26;
    for (Index n : {577u, 5000u, 8192u}) {
        Config c{64, n, 10, 64, 13};
        c.adaptive_k = false;
        MushroomBody reference(c);
        Values x;
        std::vector<Indices> expected;
        for (Index row = 0; row < rows; ++row) {
            Values input(64);
            for (Index i = 0; i < 64; ++i) {
                if (row == 1) input[i] = -1;
                if (row == 2) input[i] = i % 2;
                if (row == 3) input[i] = (int(i % 17) - 8) / 16.;
                if (row == 4) input[i] = int(i * 53 % 2048) - 1024;
                if (row == 5) input[i] = (i == 63 ? 2047 : -2047);
                if (row >= 6) input[i] = (int((i * 113 + row * 59) % 197) - 98) / (13.0 + row);
                if (row == 8 || row == 21) input[i] = i % 2 ? 0.1 : -0.7;
                if (row == 9) input[i] = i == 63 ? 0.3 : 0.1;
                if (row == 10) input[i] = i % 3 ? 1.e80 : -1.e80;
            }
            expected.push_back(reference.encode(input));
            x.insert(x.end(), input.begin(), input.end());
        }
        std::vector<long> previous(rows * c.output_dim);
        for (Index k = 1; k <= 64; ++k) {
            c.top_k = k;
            MushroomBody model(c);
            for (Index bit = 0; bit < c.output_dim; ++bit) {
                Indices set;
                for (Index id = 0; id < n; ++id)
                    if (id & (1u << bit)) set.push_back(id);
                if (set.empty()) continue;
                CHECK(set.size() >= k);
                // Pad a short final group with distinct earlier IDs.
                for (Index start = 0; start < set.size(); start += k) {
                    Indices group;
                    for (Index j = 0; j < k; ++j)
                        group.push_back(set[(start+j) % set.size()]);
                    model.remember(group, bit);
                }
            }
            const auto scores = model.predict_batch(x, 1, true);
            CHECK(scores == model.predict_batch(x, 1, false));
            for (Index row = 0; row < rows; ++row) {
                for (Index bit = 0; bit < c.output_dim; ++bit) {
                    const auto i = row * c.output_dim + bit;
                    const auto count = std::lround(k * scores[i]);
                    CHECK(count - previous[i] == long((expected[row][k-1] >> bit) & 1u));
                    previous[i] = count;
                }
            }
        }
    }
}

void decay_clock_test() {
    Config c{2, 2, 1, 1, 2};
    c.rule = LearningRule::Decay;
    c.decay = 0.25;
    c.decay_mode = DecayMode::Time;
    MushroomBody model(c, Indices{0, 1});
    model.remember({0}, 0, "a");
    model.advance_decay(500000000);
    CHECK(model.read_evidence({0}) == Values({0.5, 0}));
    auto clone = MushroomBody::deserialize(model.serialize());
    CHECK(clone.samples_seen() == 1 && clone.decay_ticks() == 500000000);
    clone.advance_decay(500000000);
    CHECK(clone.decayed_weights()[0] == 0.25);
    clone.clear_memory();
    CHECK(!clone.decay_ticks() && !clone.samples_seen());
    c.decay_mode = DecayMode::Frames;
    MushroomBody frames(c, Indices{0, 1});
    frames.remember({1}, 1);
    frames.advance_decay(2);
    CHECK(frames.read_evidence({1}) == Values({0, 0.0625}));
    c.rule = LearningRule::Binary;
    invalid([&] { MushroomBody invalid_clock(c); });
}

int main() {
    decay_clock_test();
    memory_test();
    forward_test();
    rule_test();
    adaptive_test();
    group_test();
    batch_test();
    batch_order_test();
    checkpoint_test();
    projection_test();
    std::cout << "Binary memory, forward state and projection tests passed\n";
}
