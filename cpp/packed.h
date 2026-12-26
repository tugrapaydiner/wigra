#pragma once

#include "codec.h"
#include <array>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace wigra {
namespace py = pybind11;
template <class T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;

// Rows are contiguous bitstreams. A 3-bit vector of length 512 occupies
// exactly 192 bytes, without byte padding between coordinates.
template <int bits>
void pack_codes(const uint8_t *src, uint8_t *dst, size_t size) {
  for (size_t i = 0; i < size; i += 8) {
    uint64_t word = 0;
    for (int j = 0; j < 8; ++j)
      word |= static_cast<uint64_t>(src[i + j]) << (bits * j);
    for (int j = 0; j < bits; ++j)
      *dst++ = static_cast<uint8_t>(word >> (8 * j));
  }
}

template <int bits>
void unpack_codes(const uint8_t *src, uint8_t *dst, size_t size) {
  for (size_t i = 0; i < size; i += 8) {
    uint64_t word = 0;
    for (int j = 0; j < bits; ++j)
      word |= static_cast<uint64_t>(*src++) << (j * 8);
    for (int j = 0; j < 8; ++j)
      dst[i + j] = (word >> (bits * j)) & ((1 << bits) - 1);
  }
}

inline Matrix<uint8_t> bitstream(Matrix<uint8_t> x, int bits, bool decode) {
  if (x.ndim() != 2 || bits < 1 || bits > 6 ||
      x.shape(1) % (decode ? bits : 8) != 0)
    throw py::value_error(
        "expected 1-6 bits per coordinate and groups of eight coordinates");
  auto n = x.shape(0);
  auto width = x.shape(1) / (decode ? bits : 8) * (decode ? 8 : bits);
  Matrix<uint8_t> y({n, width});
  constexpr auto pack = std::array{pack_codes<1>, pack_codes<2>, pack_codes<3>,
                                   pack_codes<4>, pack_codes<5>, pack_codes<6>};
  constexpr auto unpack =
      std::array{unpack_codes<1>, unpack_codes<2>, unpack_codes<3>,
                 unpack_codes<4>, unpack_codes<5>, unpack_codes<6>};
  if (!decode) {
    uint8_t peak = 0;
    for (py::ssize_t i = 0; i < x.size(); ++i)
      peak = std::max(peak, x.data()[i]);
    if (peak >= (1 << bits))
      throw py::value_error("code exceeds requested precision");
  }
  (decode ? unpack : pack)[bits - 1](x.data(), y.mutable_data(),
                                     decode ? y.size() : x.size());
  return y;
}

// Orthogonal randomized Hadamard transform and its transpose. The caller
// provides a single static Rademacher vector per width.
inline Matrix<float> hadamard(Matrix<float> x, Matrix<float> signs,
                              bool inverse) {
  if (x.ndim() != 2 || x.shape(1) <= 0 || x.shape(1) > 65536 ||
      (x.shape(1) & (x.shape(1) - 1)) || signs.ndim() != 1 ||
      signs.size() != x.shape(1))
    throw py::value_error("invalid transform dimensions");
  auto n = x.shape(0);
  auto width = x.shape(1);
  Matrix<float> y({n, width});
  float scale = 1.f / std::sqrt(float(width));
  for (py::ssize_t i = 0; i < n; ++i) {
    auto in = x.data(i, 0);
    auto out = y.mutable_data(i, 0);
    if (inverse)
      std::copy_n(in, width, out);
    else
      for (int j = 0; j < width; ++j)
        out[j] = in[j] * signs.data()[j];
    for (int block = 1; block < width; block *= 2)
      for (int k = 0; k < width; k += 2 * block)
        for (int j = k; j < k + block; ++j) {
          float a = out[j], b = out[j + block];
          out[j] = a + b;
          out[j + block] = a - b;
        }
    if (inverse)
      for (int j = 0; j < width; ++j)
        out[j] *= signs.data()[j] * scale;
    else
      for (int j = 0; j < width; ++j)
        out[j] *= scale;
  }
  return y;
}

inline void bind_packed(py::module_ &m) {
  m.def("bitstream", &bitstream);
  m.def("hadamard", &hadamard);
}
} // namespace wigra
