// STEPQuant adaptation for the 64 by 64 RWKV-7 affine recurrence.
#include "codec.h"
#include <array>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace wigra {

using Matrix = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Widths = py::array_t<int, py::array::c_style | py::array::forcecast>;

class DualAxis {
  static constexpr int d = 64;
  using Vec = std::array<float, d>;
  using Half = _Float16;
  struct Scratch {
    std::array<Vec, d> state;
    Vec col, num, den, proj, weight;
  };
  std::shared_ptr<Scratch> scratch = std::make_shared<Scratch>();
  int heads;
  std::vector<uint8_t> bits, data;
  std::vector<Half> scales;
  std::vector<float> impact;

  static Half scale(float x) {
    if (!(x >= 0 && x <= 65504))
      throw std::overflow_error("invalid scale");
    return static_cast<Half>(std::max(x, 0x1p-24f));
  }
  static int limit(int b) { return (1 << (b - 1)) - 1; }
  static float units(int b) { return float(1 << (8 - b)); }
  static int code(float val, int bound) {
    return int(std::nearbyint(std::clamp(val, -float(bound), float(bound))));
  }
  template <int B>
  static void expand(const uint8_t *src, float r, const Vec &c, Vec &x) {
    constexpr int bound = (1 << (B - 1)) - 1;
    r *= units(B);
    for (int j = 0; j < d; j += 4) {
      unsigned word = 0;
      for (int t = 0; t < B / 2; ++t)
        word |= unsigned(*src++) << (t * 8);
      for (int t = 0; t < 4; ++t) {
        int z = int((word >> (t * B)) & ((1u << B) - 1)) - bound;
        x[j + t] = (r * float(z)) * c[j + t];
      }
    }
  }
  template <int B> static void store(uint8_t *dst, const Vec &c, const Vec &x) {
    constexpr int bound = (1 << (B - 1)) - 1;
    for (int j = 0; j < d; j += 4) {
      unsigned word = 0;
      for (int t = 0; t < 4; ++t)
        word |= unsigned(code(x[j + t] / c[j + t], bound) + bound) << (t * B);
      for (int t = 0; t < B / 2; ++t)
        *dst++ = uint8_t(word >> (t * 8));
    }
  }
  void unpack(int offset, const uint8_t *src, const Half *row) {
    auto &w = *scratch;
    for (int j = 0; j < d; ++j)
      w.col[j] = row[d + j];
    for (int i = 0; i < d; ++i) {
      int b = bits[offset + i];
      Vec &x = w.state[i];
      switch (b) {
      case 2:
        expand<2>(src, row[i], w.col, x);
        break;
      case 4:
        expand<4>(src, row[i], w.col, x);
        break;
      case 6:
        expand<6>(src, row[i], w.col, x);
        break;
      case 8:
        expand<8>(src, row[i], w.col, x);
        break;
      case 16:
        for (int j = 0; j < d; ++j) {
          Half v;
          std::memcpy(&v, src + 2 * j, 2);
          x[j] = v;
        }
        break;
      }
      src += b * (d / 8);
    }
  }
  // Each non-pivot row is normalized by its scale and code lattice.
  // The shared columns start at absmax and take one weighted LS step.
  uint8_t *write(int offset, uint8_t *dst, Half *row) {
    auto &w = *scratch;
    w.col.fill(0x1p-24f);
    for (int i = 0; i < d; ++i) {
      const int b = bits[offset + i];
      if (b == 16)
        continue;
      Vec &x = w.state[i];
      float mag = 0;
      for (float a : x)
        mag += std::abs(a);
      const float importance = impact[offset + i];
      row[i] = scale(std::sqrt((mag / d) / importance));
      const float s = units(b) * float(row[i]);
      const float z = importance * s;
      w.weight[i] = z * z;
      const float inv = 1 / s, base = 1.f / limit(b);
      for (int j = 0; j < d; ++j) {
        x[j] *= inv;
        w.col[j] = std::max(w.col[j], std::abs(x[j]) * base);
      }
    }
    w.num.fill(0);
    w.den.fill(0);
    for (int i = 0; i < d; ++i) {
      const int b = bits[offset + i];
      if (b == 16)
        continue;
      const Vec &x = w.state[i];
      for (int j = 0; j < d; ++j) {
        float z = float(code(x[j] / w.col[j], limit(b)));
        float a = z * w.weight[i];
        w.num[j] += x[j] * a;
        w.den[j] += z * a;
      }
    }
    for (int j = 0; j < d; ++j) {
      row[d + j] = scale(w.den[j] > 0 ? w.num[j] / w.den[j] : w.col[j]);
      w.col[j] = row[d + j];
    }
    for (int i = 0; i < d; ++i) {
      int b = bits[offset + i];
      const Vec &x = w.state[i];
      switch (b) {
      case 2:
        store<2>(dst, w.col, x);
        break;
      case 4:
        store<4>(dst, w.col, x);
        break;
      case 6:
        store<6>(dst, w.col, x);
        break;
      case 8:
        store<8>(dst, w.col, x);
        break;
      case 16:
        for (int j = 0; j < d; ++j) {
          if (!(std::abs(x[j]) <= 65504))
            throw std::overflow_error("invalid pivot");
          Half val = static_cast<Half>(x[j]);
          std::memcpy(dst + 2 * j, &val, 2);
        }
        break;
      }
      dst += b * (d / 8);
    }
    return dst;
  }

public:
  DualAxis(Widths widths, Matrix weights, size_t budget) {
    if (widths.ndim() != 2 || widths.shape(1) != d || widths.shape(0) < 1 ||
        widths.shape(0) > 1024 || weights.ndim() != 2 ||
        weights.shape(0) != widths.shape(0) || weights.shape(1) != d)
      throw py::value_error("expected two [heads,64] arrays");
    heads = int(widths.shape(0));
    size_t n = 0;
    bits.resize(heads * d);
    impact.resize(heads * d);
    for (int i = 0; i < heads * d; ++i) {
      const int b = widths.data()[i];
      const float w = weights.data()[i];
      if ((b != 2 && b != 4 && b != 6 && b != 8 && b != 16) ||
          !(w >= 1.e-8f && w <= 1.e8f))
        throw py::value_error("invalid width or impact factor");
      bits[i] = uint8_t(b);
      impact[i] = w;
      n += b * (d / 8);
    }
    data.resize(n);
    scales.resize(heads * 2 * d);
    if (state_bytes() > budget)
      throw py::value_error("dual-axis state exceeds budget");
  }
  size_t workspace_bytes() const { return sizeof(Scratch); }
  size_t state_bytes() const { return bytes(data) + bytes(scales); }
  size_t config_bytes() const { return bytes(impact) + bytes(bits); }
  bool share_workspace(const DualAxis &peer) {
    scratch = peer.scratch;
    return true;
  }
  void reset() {
    std::fill(data.begin(), data.end(), 0);
    std::fill(scales.begin(), scales.end(), 0);
  }
  Matrix affine(Matrix q, Matrix k, Matrix v, Matrix decay, Matrix left,
                Matrix right) {
    if (q.ndim() != 3)
      throw py::value_error("expected [time,heads,64]");
    for (const auto *a : {&q, &k, &v, &decay, &left, &right})
      if (a->ndim() != 3 || a->shape(0) != q.shape(0) || a->shape(1) != heads ||
          a->shape(2) != d)
        throw py::value_error("inconsistent affine inputs");
    Matrix out({q.shape(0), q.shape(1), q.shape(2)});
    auto &w = *scratch;
    for (py::ssize_t t = 0; t < q.shape(0); ++t) {
      uint8_t *p = data.data();
      for (int h = 0; h < heads; ++h) {
        size_t start = (size_t(t) * heads + h) * d;
        Half *row = scales.data() + 2 * h * d;
        unpack(h * d, p, row);
        w.proj.fill(0.f);
        float *y = out.mutable_data() + start;
        std::fill_n(y, d, 0.f);
        for (int i = 0; i < d; ++i)
          add(w.proj.data(), w.state[i].data(), right.data()[start + i], d);
        for (int i = 0; i < d; ++i) {
          auto &x = w.state[i];
          float a = decay.data()[start + i], l = left.data()[start + i],
                key = k.data()[start + i];
          for (int j = 0; j < d; ++j)
            x[j] = a * x[j] + l * w.proj[j] + key * v.data()[start + j];
          add(y, x.data(), q.data()[start + i], d);
        }
        p = write(h * d, p, row);
      }
    }
    return out;
  }
};
PYBIND11_MODULE(_dual, m) {
  py::class_<DualAxis>(m, "DualAxis")
      .def(py::init<Widths, Matrix, size_t>())
      .def("affine", &DualAxis::affine)
      .def("reset", &DualAxis::reset)
      .def("share_workspace", &DualAxis::share_workspace)
      .def_property_readonly("workspace_bytes", &DualAxis::workspace_bytes)
      .def_property_readonly("state_bytes", &DualAxis::state_bytes)
      .def_property_readonly("config_bytes", &DualAxis::config_bytes);
}
} // namespace wigra
