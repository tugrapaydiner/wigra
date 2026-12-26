#include "cache.h"
#include "dense.h"
#include "packed.h"
#include "periodic.h"
#include "rank.h"
#include "subspace.h"
#include <climits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <type_traits>

namespace py = pybind11;
using namespace pybind11::literals;
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

namespace wigra {

template <class T>
py::object stream(T &m, Array q, Array k, Array v, Array alpha, Array beta,
                  bool trace, const Array *right, const Array *gate = nullptr) {
  int h = m.heads(), d = m.dim(), e = m.value_dim();
  if (q.ndim() != 3 || q.shape(0) > INT_MAX)
    throw py::value_error("expected [time, heads, dim]");
  int n = static_cast<int>(q.shape(0));
  auto check = [&](const Array &a, int width) {
    if (a.ndim() != (width ? 3 : 2) || a.shape(0) != n || a.shape(1) != h ||
        (width && a.shape(2) != width))
      throw py::value_error("invalid input shape");
  };
  check(q, d);
  check(k, d);
  check(v, e);
  check(alpha, right ? d : 0);
  check(beta, right ? d : 0);
  if (right)
    check(*right, d);
  if (gate)
    check(*gate, e);
  py::array_t<float> y({n, h, e});
  py::array_t<int> ranks;
  py::array_t<float> loss;
  if (trace) {
    ranks = py::array_t<int>({n, h});
    loss = py::array_t<float>({n, h});
  }
  for (int t = 0; t < n; ++t) {
    size_t i = size_t(t) * h;
    if constexpr (std::is_same_v<T, SubspaceMemory>) {
      if (gate) {
        m.step(q.data() + i * d, k.data() + i * d, v.data() + i * e, nullptr,
               nullptr, y.mutable_data() + i * e,
               trace ? ranks.mutable_data() + i : nullptr,
               trace ? loss.mutable_data() + i : nullptr, alpha.data() + i * d,
               beta.data() + i * d, right->data() + i * d,
               gate->data() + i * e);
        continue;
      }
    }
    m.step(q.data() + i * d, k.data() + i * d, v.data() + i * e,
           right ? nullptr : alpha.data() + i,
           right ? nullptr : beta.data() + i, y.mutable_data() + i * e,
           trace ? ranks.mutable_data() + i : nullptr,
           trace ? loss.mutable_data() + i : nullptr,
           right ? alpha.data() + i * d : nullptr,
           right ? beta.data() + i * d : nullptr,
           right ? right->data() + i * d : nullptr);
  }
  if (trace)
    return py::make_tuple(y, ranks, loss);
  return y;
}

template <class T> void common(py::class_<T> &cls) {
  if constexpr (!std::is_same_v<T, CacheMemory>)
    cls.def("share_workspace", &T::share_workspace, "other"_a,
            "Reuse temporary buffers across sequential layers with compatible "
            "shapes.");
  if constexpr (requires(T &cell) { cell.paired_unpack(true); })
    cls.def("paired_unpack", &T::paired_unpack, "enable"_a,
            "Decode two INT4 coordinates per byte. Other precisions are "
            "unchanged.");
  cls.def_property_readonly("state_bytes", &T::state_bytes)
      .def_property_readonly("workspace_bytes", &T::workspace_bytes)
      .def_property_readonly("config_bytes", &T::config_bytes)
      .def("reset", &T::reset)
      .def(
          "run",
          [](T &m, Array q, Array k, Array v, Array a, Array b, bool trace) {
            return stream(m, q, k, v, a, b, trace, nullptr);
          },
          "q"_a, "k"_a, "v"_a, "alpha"_a, "beta"_a, "trace"_a = false)
      .def(
          "affine",
          [](T &m, Array q, Array k, Array v, Array decay, Array left,
             Array right, bool trace) {
            return stream(m, q, k, v, decay, left, trace, &right);
          },
          "q"_a, "k"_a, "v"_a, "decay"_a, "left"_a, "right"_a,
          "trace"_a = false);
}

PYBIND11_MODULE(_native, m) {
  bind_packed(m);
  auto rank = py::class_<RankMemory>(m, "RankMemory");
  rank.def(py::init<int, int, int, int, int, const std::string &, int, int,
                    float, std::vector<float>, std::vector<int>,
                    std::vector<float>, float, float, int>(),
           "heads"_a, "key_dim"_a, "value_dim"_a, "ranks"_a, "bits"_a,
           "policy"_a, "floor"_a, "cap"_a, "relative"_a, "weights"_a,
           "quotas"_a, "metric"_a, "anchor"_a, "friction"_a, "pivots"_a = 1);
  rank.def("dense", [](RankMemory &memory) {
    py::array_t<float> dense(
        {memory.heads(), memory.dim(), memory.value_dim()});
    memory.unpack(dense.mutable_data());
    return dense;
  });
  common(rank);
  auto dense = py::class_<MatrixMemory>(m, "MatrixMemory");
  dense.def(py::init<int, int, int, int, int, const std::string &>(), "heads"_a,
            "key_dim"_a, "value_dim"_a, "width"_a, "bits"_a, "policy"_a);
  common(dense);
  auto sub = py::class_<SubspaceMemory>(m, "SubspaceMemory");
  sub.def(py::init<int, int, int, int, int, std::vector<float>,
                   const RankMemory *, bool>(),
          "heads"_a, "key_dim"_a, "value_dim"_a, "rank"_a, "bits"_a, "basis"_a,
          "residual"_a, "compact"_a = false);
  common(sub);
  sub.def(
      "state8",
      [](const SubspaceMemory &m) {
        auto [core, counts, residual] = m.state8();
        auto copy = [](auto x) {
          return py::bytes(reinterpret_cast<const char *>(x.data()),
                           x.size_bytes());
        };
        return py::make_tuple(copy(core), copy(counts), copy(residual));
      },
      "Copy packed INT8 core, per-head counts and occupied residual slots.");
  sub.def("set_forecast", &SubspaceMemory::set_forecast)
      .def_property_readonly("uses_gate", &SubspaceMemory::uses_gate)
      .def(
          "conditioned",
          [](SubspaceMemory &m, Array q, Array k, Array v, Array decay,
             Array left, Array right, Array gate, bool trace) {
            return stream(m, q, k, v, decay, left, trace, &right, &gate);
          },
          "q"_a, "k"_a, "v"_a, "decay"_a, "left"_a, "right"_a, "gate"_a,
          "trace"_a = false);
  auto periodic = py::class_<PeriodicMemory>(m, "PeriodicMemory");
  periodic.def(py::init<int, int, int, int, int, int>(), "heads"_a, "key_dim"_a,
               "value_dim"_a, "bits"_a, "group"_a, "period"_a);
  common(periodic);
  auto cache = py::class_<CacheMemory>(m, "CacheMemory");
  cache.def(py::init<int, int, int, int, int, const std::string &, float>(),
            "heads"_a, "key_dim"_a, "value_dim"_a, "entries"_a, "bits"_a,
            "policy"_a, "temperature"_a);
  common(cache);
}
} // namespace wigra
