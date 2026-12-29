// Stream a value-centered diagonal-plus-rank-one recurrence without
// materializing a transformed sequence. Both solvers use the same maps.
#include "wigra_ritz.h"
#include <climits>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <subspace.h>

namespace py = pybind11;

namespace {
using Array = py::array_t<float, py::array::c_style>;

// Keep the eight accumulators and pairwise reduction of a contiguous
// NumPy float32 sum. Changing this order can change later packed ranks.
float sum(const float *a, int n) {
  if (n > 128) {
    const int m = n / 16 * 8;
    return sum(a, m) + sum(a + m, n - m);
  }
  int j = 0;
  float result = -0.f;
  if (n >= 8) {
    float lane[8];
    std::copy_n(a, 8, lane);
    j = 8;
    for (; j + 8 <= n; j += 8)
      for (int i = 0; i < 8; ++i)
        lane[i] += a[j + i];
    result = ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
             ((lane[4] + lane[5]) + (lane[6] + lane[7]));
  }
  for (; j < n; ++j)
    result += a[j];
  return result;
}

void reflect(float *x, const float *u, float *temp, int n) {
  for (int i = 0; i < n; ++i)
    temp[i] = x[i] * u[i];
  const float gain = 2 * sum(temp, n);
  // Round the product before subtraction even on machines with FMA.
  for (int i = 0; i < n; ++i)
    temp[i] = u[i] * gain;
  for (int i = 0; i < n; ++i)
    x[i] -= temp[i];
}

template <class T>
py::object run(T &cell, Array scale, Array gain, Array u, Array q, Array k,
               Array v, Array decay, Array left, Array right, bool trace) {
  const int h = cell.heads(), d = cell.dim(), r = cell.value_dim(), e = r + 1;
  if (q.ndim() != 3 || q.shape(0) > INT_MAX || cell.uses_gate())
    throw py::value_error("expected a plain affine stream");
  const int n = static_cast<int>(q.shape(0));
  auto check = [&](const Array &a, int width, bool stream) {
    const int depth = stream ? 3 : 2;
    if (a.ndim() != depth || a.shape(depth - 2) != h ||
        a.shape(depth - 1) != width || (stream && a.shape(0) != n) ||
        reinterpret_cast<std::uintptr_t>(a.data()) % alignof(float))
      throw py::value_error("invalid affine dimensions or alignment");
  };
  check(scale, d, false);
  check(gain, e, false);
  check(u, e, false);
  for (auto *a : {&q, &k, &left, &right, &decay})
    check(*a, d, true);
  check(v, e, true);
  Array out({n, h, e});
  py::array_t<int> ranks;
  Array loss;
  if (trace) {
    ranks = py::array_t<int>({n, h});
    loss = Array({n, h});
  }
  const std::size_t keys = std::size_t(h) * d, values = std::size_t(h) * r;
  std::vector<float> work(4 * keys + 2 * values + e);
  auto *qs = work.data(), *ks = qs + keys, *ls = ks + keys, *rs = ls + keys;
  auto *vs = rs + keys, *ys = vs + values, *temp = ys + values;
  for (int t = 0; t < n; ++t) {
    const auto offset = std::size_t(t) * h;
    const auto a = offset * d;
    auto *y = out.mutable_data() + offset * e;
    for (std::size_t j = 0; j < keys; ++j) {
      const float s = scale.data()[j];
      qs[j] = q.data()[a + j] / s;
      ks[j] = k.data()[a + j] * s;
      ls[j] = left.data()[a + j] * s;
      rs[j] = right.data()[a + j] / s;
    }
    for (int i = 0; i < h; ++i) {
      const auto b = std::size_t(i) * e;
      for (int j = 0; j < e; ++j)
        y[b + j] = v.data()[offset * e + b + j] * gain.data()[b + j];
      reflect(y + b, u.data() + b, temp, e);
      std::copy_n(y + b, r, vs + std::size_t(i) * r);
    }
    cell.step(qs, ks, vs, nullptr, nullptr, ys,
              trace ? ranks.mutable_data() + offset : nullptr,
              trace ? loss.mutable_data() + offset : nullptr, decay.data() + a,
              ls, rs);
    for (int i = 0; i < h; ++i) {
      const auto b = std::size_t(i) * e;
      std::copy_n(ys + std::size_t(i) * r, r, y + b);
      y[b + r] = 0;
      reflect(y + b, u.data() + b, temp, e);
      for (int j = 0; j < e; ++j)
        y[b + j] /= gain.data()[b + j];
    }
  }
  if (trace)
    return py::make_tuple(out, ranks, loss);
  return out;
}
} // namespace

PYBIND11_MODULE(_wigra_affine, m) {
  m.doc() = "Coordinate changes and Ritz allocation for the centered recurrent "
            "state.";
  using Allocator = wigra::ritz::Memory;
  py::class_<Allocator>(m, "Ritz")
      .def(py::init<int, int, int, int, bool, bool, float, std::vector<int>,
                    std::vector<float>, std::vector<float>, std::vector<float>,
                    bool>())
      .def(py::init<int, int, int, int, bool, bool, float, std::vector<int>,
                    std::vector<float>, std::vector<float>, std::vector<float>,
                    bool, int64_t, std::vector<int>>())
      .def(py::init<int, int, int, int, bool, bool, float, std::vector<int>,
                    std::vector<float>, std::vector<float>, std::vector<float>,
                    bool, int64_t, std::vector<int>, bool>())
      .def("reset", &Allocator::reset)
      .def("share_workspace", &Allocator::share_workspace)
      .def_property_readonly("state_bytes", &Allocator::state_bytes)
      .def_property_readonly("workspace_bytes", &Allocator::workspace_bytes)
      .def_property_readonly("config_bytes", &Allocator::config_bytes);
  m.def("run", &run<wigra::SubspaceMemory>, py::arg("cell"),
        py::arg("scale").noconvert(), py::arg("gain").noconvert(),
        py::arg("normal").noconvert(), py::arg("q").noconvert(),
        py::arg("k").noconvert(), py::arg("v").noconvert(),
        py::arg("decay").noconvert(), py::arg("left").noconvert(),
        py::arg("right").noconvert(), py::arg("trace"));
  m.def("run", &run<Allocator>, py::arg("cell"), py::arg("scale").noconvert(),
        py::arg("gain").noconvert(), py::arg("normal").noconvert(),
        py::arg("q").noconvert(), py::arg("k").noconvert(),
        py::arg("v").noconvert(), py::arg("decay").noconvert(),
        py::arg("left").noconvert(), py::arg("right").noconvert(),
        py::arg("trace"));
}
