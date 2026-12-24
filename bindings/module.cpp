#include "mushroomnet/mushroom_body.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

namespace py = pybind11;
using namespace mushroomnet;

namespace {
template <typename T>
using Array = py::array_t<T, py::array::c_style>;

// Copy even unaligned NumPy buffers safely. No array borrows the model's storage.
template <typename T>
std::vector<T> to_vector(const Array<T>& a) {
    std::vector<T> result(a.size());
    if (a.size())
        std::memcpy(result.data(), a.data(), a.nbytes());
    return result;
}

template <typename T>
py::array_t<T> to_array(const std::vector<T>& v) {
    py::array_t<T> result(v.size());
    std::memcpy(result.mutable_data(), v.data(), v.size() * sizeof(T));
    return result;
}
template <typename Feature, bool WithCoverage = false>
auto predict_batch(const MushroomBody& self, const Array<Feature>& x,
                                  Index threads, bool simd) {
    const auto& c = self.config();
    if (x.ndim() != 2 || x.shape(1) != c.input_dim ||
        (x.size() && reinterpret_cast<std::uintptr_t>(x.data()) % alignof(Feature)))
        throw py::value_error("expected aligned (rows, input_dim) matrix");
    py::array_t<double> out({x.shape(0), static_cast<py::ssize_t>(c.output_dim)});
    // Keep the GIL so Python writers cannot change the model mid-batch.
    // Native workers touch only the disjoint output rows assigned to them.
    if constexpr (WithCoverage) {
        py::array_t<double> coverage({x.shape(0), static_cast<py::ssize_t>(c.output_dim)});
        self.predict_batch_with_coverage_into(x.data(), x.shape(0), out.mutable_data(),
                                              coverage.mutable_data(), threads, simd);
        return py::make_tuple(out, coverage);
    } else {
        self.predict_batch_into(x.data(), x.shape(0), out.mutable_data(), threads, simd);
        return out;
    }
}
}  // namespace

PYBIND11_MODULE(_core, m) {
    py::class_<ForwardState>(m, "ForwardState")
        .def_property_readonly("k", [](const ForwardState& state) { return state.active().size(); })
        .def_property_readonly("active", [](const ForwardState& state) {
            return to_array(state.active());
        })
        .def_property_readonly("output", [](const ForwardState& state) {
            return to_array(state.output());
        })
        .def_property_readonly("evidence", [](const ForwardState& state) {
            return to_array(state.evidence());
        })
        .def_property_readonly("coverage", [](const ForwardState& state) {
            return to_array(state.coverage());
        })
        .def("read_evidence", [](const ForwardState& state) {
            return to_array(state.read_evidence());
        })
        .def("read", [](const ForwardState& state) { return to_array(state.read()); })
        .def("learn", &ForwardState::learn, py::arg("label"), py::arg("group") = "");

    py::class_<MushroomBody, std::shared_ptr<MushroomBody>>(m, "MushroomBody")
        .def(py::init([](Index d, Index n, Index f, Index k, Index outputs,
                         Index seed, py::object wiring, const std::string& rule, double decay,
                         bool adaptive_k, Index min_k, const std::string& mode) {
            Config config{d, n, f, k, outputs, seed};
            if (rule == "count") config.rule = LearningRule::Count;
            else if (rule == "decay") config.rule = LearningRule::Decay;
            else if (rule != "binary") throw py::value_error("unknown learning_rule");
            config.decay = decay;
            if (mode == "frames") config.decay_mode = DecayMode::Frames;
            else if (mode == "time") config.decay_mode = DecayMode::Time;
            else if (mode != "writes") throw py::value_error("unknown decay mode");
            config.adaptive_k = adaptive_k;
            config.min_k = min_k;
            if (wiring.is_none())
                return MushroomBody(config);
            return MushroomBody(config, to_vector(wiring.cast<Array<Index>>()));
        }))
        .def("advance_decay", &MushroomBody::advance_decay)
        .def_property_readonly("decay_ticks", &MushroomBody::decay_ticks)
        .def_property_readonly("decay_mode", [](const MushroomBody& self) {
            const auto mode = self.config().decay_mode;
            return mode == DecayMode::Time ? "time" : mode == DecayMode::Frames ? "frames" : "writes";
        })
        .def("serialize", [](const MushroomBody& self) { return py::bytes(self.serialize()); })
        .def_static("deserialize", [](std::string_view data) {
            auto model = std::make_shared<MushroomBody>(MushroomBody::deserialize(data));
            const auto& c = model->config();
            const char* rule = c.rule == LearningRule::Binary ? "binary" :
                               c.rule == LearningRule::Count ? "count" : "decay";
            return py::make_tuple(model, c.input_dim, c.output_dim, rule, c.decay);
        })
        .def("encode", [](const MushroomBody& self, const Array<double>& x) {
            return to_array(self.encode(to_vector(x)));
        })
        .def("forward", [](std::shared_ptr<MushroomBody> self, const Array<double>& x) {
            return ForwardState(std::move(self), to_vector(x));
        })
        .def("forward_candidates", [](std::shared_ptr<MushroomBody> self, const Array<Index>& ids) {
            return ForwardState(std::move(self), to_vector(ids), ForwardState::Projected{});
        }, py::arg("ids").noconvert())
        // BEGIN ordered candidate batches
        .def("candidate_batch", [](const std::shared_ptr<MushroomBody>& self,
                                    const Array<Index>& ids, const Array<Index>& labels,
                                    const std::string& group, bool write, bool record,
                                    bool novelty) {
            const auto& c = self->config();
            if (ids.ndim() != 2 || ids.shape(1) != c.top_k || labels.ndim() != 1 ||
                labels.size() != ids.shape(0))
                throw py::value_error("expected (rows, top_k) candidates and one label per row");
            auto y = to_vector(labels);
            for (auto label : y)
                if (label >= c.output_dim) throw py::value_error("label outside output range");
            py::array_t<double> scores({ids.shape(0), py::ssize_t(record ? c.output_dim : 0)});
            py::array_t<double> novelty_values(novelty ? ids.shape(0) : 0);
            // Keep the GIL. GPU projection of the next chunk can run while
            // each frame here sees exactly the writes of its predecessors.
            for (py::ssize_t i = 0; i < ids.shape(0); ++i) {
                Indices row(c.top_k);
                std::memcpy(row.data(), ids.data(i, 0), c.top_k * sizeof(Index));
                ForwardState frame(self, std::move(row), ForwardState::Projected{});
                if (record)
                    std::memcpy(scores.mutable_data(i, 0), frame.output().data(),
                                c.output_dim * sizeof(double));
                if (novelty) {
                    const auto& hits = frame.coverage();
                    novelty_values.mutable_at(i) = 1. - *std::max_element(hits.begin(), hits.end());
                }
                if (write) frame.learn(y[i], group);
            }
            return py::make_tuple(scores, novelty_values);
        }, py::arg("ids").noconvert(), py::arg("labels").noconvert(), py::arg("group"),
           py::arg("write"), py::arg("record"), py::arg("novelty"))
        // END ordered candidate batches
        .def_property_readonly("revision", &MushroomBody::revision)
        .def("predict", [](const MushroomBody& self, const Array<double>& x) {
            return to_array(self.predict(to_vector(x)));
        })
        .def("predict_batch", &predict_batch<float>, py::arg("x").noconvert(),
             py::arg("threads"), py::arg("simd"))
        .def("predict_batch", &predict_batch<double>, py::arg("x").noconvert(),
             py::arg("threads"), py::arg("simd"))
        .def("decision_inputs", &predict_batch<float, true>, py::arg("x").noconvert(),
             py::arg("threads"), py::arg("simd"))
        .def("decision_inputs", &predict_batch<double, true>, py::arg("x").noconvert(),
             py::arg("threads"), py::arg("simd"))
        .def_static("simd_available", &MushroomBody::simd_available)
        .def("evidence", [](const MushroomBody& self, const Array<double>& x) {
            return to_array(self.read_evidence(self.encode(to_vector(x))));
        })
        .def("learn", [](MushroomBody& self, const Array<double>& x, Index label,
                         const std::string& group) {
            self.learn(to_vector(x), label, group);
        }, py::arg("x"), py::arg("label"), py::arg("group") = "")
        .def("consolidate", &MushroomBody::consolidate)
        .def("release", &MushroomBody::release)
        .def("forget", &MushroomBody::forget)
        .def_property_readonly("groups", [](const MushroomBody& self) {
            py::dict result;
            for (const auto& [name, info] : self.groups()) {
                py::dict group;
                group["writes"] = info.writes;
                group["synapses"] = info.synapses;
                group["consolidated"] = info.consolidated;
                result[py::str(name)] = group;
            }
            return result;
        })
        .def("clear_memory", &MushroomBody::clear_memory)
        .def_property("adaptive_k", [](const MushroomBody& self) { return self.config().adaptive_k; },
                      &MushroomBody::set_adaptive_k)
        .def_property_readonly("min_k", [](const MushroomBody& self) { return self.config().min_k; })
        .def_property_readonly("top_k", [](const MushroomBody& self) { return self.config().top_k; })
        .def_property_readonly("weights", [](const MushroomBody& self) {
            const auto& c = self.config();
            if (c.rule == LearningRule::Count)
                return to_array(self.counts()).reshape({c.output_dim, c.kc_dim});
            if (c.rule == LearningRule::Decay)
                return to_array(self.decayed_weights()).reshape({c.output_dim, c.kc_dim});
            return to_array(self.weights()).reshape({c.output_dim, c.kc_dim});
        })
        .def_property_readonly("wiring", [](const MushroomBody& self) {
            const auto& c = self.config();
            return to_array(self.wiring()).reshape({c.kc_dim, c.fan_in});
        })
        .def("stats", [](const MushroomBody& self) {
            const auto& c = self.config();
            py::dict result;
            result["samples_seen"] = self.samples_seen();
            result["adaptive_k"] = c.adaptive_k;
            result["min_k"] = c.min_k;
            result["top_k"] = c.top_k;
            result["mean_write_k"] = self.mean_write_k();
            result["mean_write_ratio"] = self.mean_write_k() / c.kc_dim;
            result["activation_ratio"] = static_cast<double>(c.top_k) / c.kc_dim;
            const auto occupancy = self.occupancy();
            result["occupancy"] = to_array(occupancy);
            if (c.rule == LearningRule::Binary)
                result["saturation"] = to_array(occupancy);
            else
                result["saturation"] = py::none();
            result["storage_bytes"] = self.storage_bytes();
            result["group_bytes"] = self.group_bytes();
            return result;
        });
}
