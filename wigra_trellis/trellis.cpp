// Circular bit-window quantization, using the length-10 CPTC map in
// SealKV Appendix F. A constrained second pass closes the state path.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace py = pybind11;
namespace {
using Byte = std::uint8_t;
template <class T> using Matrix = py::array_t<T, py::array::c_style>;

constexpr int window = 10;
constexpr int levels = 127;
constexpr int lanes = 16;
constexpr int mask = (1 << window) - 1;
constexpr float infinity = std::numeric_limits<float>::infinity();
constexpr auto indices = [] {
  std::array<Byte, mask + 1> result{};
  for (int w = 0; w <= mask; ++w)
    result[w] = ((231 * w & mask) >> 4) + ((312 * w & mask) >> 4);
  return result;
}();

struct alignas(64) Costs {
  float x[lanes];
};

// The history stores only the winning b bits per state and time, in
// bit planes across 16 independent rows. Lowest code wins an exact tie.
template <int bits> struct Winner {
  std::uint16_t plane[bits];
  int code(int j) const {
    int x = 0;
    for (int i = 0; i < bits; ++i)
      x |= ((plane[i] >> j) & 1) << i;
    return x;
  }
};

template <int bits>
void advance(const Costs *from, const Costs *loss, Costs *to,
             Winner<bits> *link) {
  constexpr int states = 1 << (window - bits);
  constexpr int moves = 1 << bits;
  for (int dest = 0; dest < states; ++dest) {
    const int base = dest * moves;
#ifdef __AVX512F__
    auto candidate = [&](int w) {
      return _mm512_add_ps(_mm512_load_ps(from[w & (states - 1)].x),
                           _mm512_load_ps(loss[indices[w]].x));
    };
    __m512 best = candidate(base);
    __m512i code = _mm512_setzero_si512();
    for (int step = 1; step < moves; ++step) {
      const __m512 value = candidate(base + step);
      const auto wins = _mm512_cmp_ps_mask(value, best, _CMP_LT_OQ);
      code = _mm512_mask_set1_epi32(code, wins, step);
      best = _mm512_mask_mov_ps(best, wins, value);
    }
    _mm512_store_ps(to[dest].x, best);
    for (int i = 0; i < bits; ++i)
      link[dest].plane[i] =
          _mm512_test_epi32_mask(code, _mm512_set1_epi32(1 << i));
#else
    int code[lanes] = {};
    for (int j = 0; j < lanes; ++j)
      to[dest].x[j] = from[base & (states - 1)].x[j] + loss[indices[base]].x[j];
    for (int step = 1; step < moves; ++step) {
      const int w = base + step;
      for (int j = 0; j < lanes; ++j) {
        const float value = from[w & (states - 1)].x[j] + loss[indices[w]].x[j];
        const bool take = value < to[dest].x[j];
        to[dest].x[j] = take ? value : to[dest].x[j];
        code[j] = take ? step : code[j];
      }
    }
    for (int i = 0; i < bits; ++i) {
      int word = 0;
      for (int j = 0; j < lanes; ++j)
        word |= ((code[j] >> i) & 1) << j;
      link[dest].plane[i] = static_cast<std::uint16_t>(word);
    }
#endif
  }
}

template <int bits>
void solve(int n, int rows, int span, const float *values, const float *book,
           Byte *output, float *lower) {
  constexpr int states = 1 << (window - bits);
  const int stride = (n * bits + 7) / 8;
  std::vector<Costs> a(states), z(states);
  std::vector<Winner<bits>> trace(n * states);
  std::vector<Byte> symbols(lanes * n);
  Costs loss[levels];
  for (int start = 0; start < rows; start += lanes) {
    const int count = std::min(lanes, rows - start);
    int left[lanes] = {}, right[lanes] = {};
    for (bool bridge : {false, true}) {
      // Pass one relaxes the circular constraint completely. Pass
      // two rejoins the ends while keeping the middle path fixed.
      const int length = bridge ? 2 * span : n;
      auto position = [&](int t) {
        if (!bridge)
          return t;
        return t < span ? t + n - span : t - span;
      };
      for (int k = 0; k < states; ++k)
        for (int j = 0; j < lanes; ++j)
          a[k].x[j] = !bridge || k == right[j] ? 0.f : infinity;
      for (int t = 0; t < length; ++t) {
        const int i = position(t);
        Costs x;
        for (int j = 0; j < lanes; ++j)
          x.x[j] = values[std::size_t(start + std::min(j, count - 1)) * n + i];
        for (int k = 0; k < levels; ++k)
          for (int j = 0; j < lanes; ++j) {
            const float d = x.x[j] - book[k];
            loss[k].x[j] = d * d;
          }
        advance<bits>(a.data(), loss, z.data(), trace.data() + t * states);
        a.swap(z);
      }
      for (int j = 0; j < count; ++j) {
        int state = bridge ? left[j] : 0;
        if (!bridge) {
          for (int k = 1; k < states; ++k)
            if (a[k].x[j] < a[state].x[j])
              state = k;
          lower[start + j] = a[state].x[j];
        }
        if (!std::isfinite(a[state].x[j]))
          throw std::overflow_error("nonfinite trellis path");
        for (int t = length - 1; t >= 0; --t) {
          int code = trace[t * states + state].code(j);
          symbols[j * n + position(t)] = static_cast<Byte>(code);
          state = ((state << bits) | code) & (states - 1);
          if (!bridge && t == span)
            left[j] = state;
          if (!bridge && t == n - span)
            right[j] = state;
        }
        if (bridge && state != right[j])
          throw std::logic_error("inconsistent path endpoints");
      }
    }
    for (int j = 0; j < count; ++j) {
      auto *p = output + std::size_t(start + j) * stride;
      unsigned buffer = 0;
      int valid = 0;
      for (int t = 0; t < n; ++t) {
        buffer |= unsigned(symbols[j * n + t]) << valid;
        valid += bits;
        if (valid >= 8) {
          *p++ = static_cast<Byte>(buffer);
          buffer >>= 8;
          valid -= 8;
        }
      }
      if (valid)
        *p = static_cast<Byte>(buffer);
    }
  }
}

void validate(py::ssize_t rows, py::ssize_t n, int bits,
              const Matrix<float> &book) {
  if (rows < 1 || rows > 65536 || n < 1 || n > 8192 || bits < 1 || bits > 6 ||
      n * bits < window)
    throw std::invalid_argument("invalid trellis dimensions or width");
  if (book.ndim() != 1 || book.size() != levels ||
      reinterpret_cast<std::uintptr_t>(book.data()) % alignof(float) ||
      !std::all_of(book.data(), book.data() + levels,
                   [](float x) { return std::isfinite(x); }))
    throw std::invalid_argument("expected 127 finite reconstruction levels");
}

py::tuple encode(const Matrix<float> &x, int bits, int span,
                 const Matrix<float> &book) {
  if (x.ndim() != 2 ||
      reinterpret_cast<std::uintptr_t>(x.data()) % alignof(float))
    throw std::invalid_argument("expected rows of floats");
  validate(x.shape(0), x.shape(1), bits, book);
  int n = x.shape(1), rows = x.shape(0);
  if (span < 1 || span > n / 2 || 2 * span * bits < window - bits)
    throw std::invalid_argument("insufficient span to connect boundary states");
  Matrix<Byte> packed({rows, (n * bits + 7) / 8});
  Matrix<float> lower(rows);
  constexpr decltype(&solve<1>) implementations[] = {
      solve<1>, solve<2>, solve<3>, solve<4>, solve<5>, solve<6>};
  {
    py::gil_scoped_release release;
    implementations[bits - 1](n, rows, span, x.data(), book.data(),
                              packed.mutable_data(), lower.mutable_data());
  }
  return py::make_tuple(packed, lower);
}

Matrix<float> decode(const Matrix<Byte> &packed, int n, int bits,
                     const Matrix<float> &book) {
  if (packed.ndim() != 2)
    throw std::invalid_argument("expected packed rows");
  validate(packed.shape(0), n, bits, book);
  const int stride = (n * bits + 7) / 8;
  if (packed.shape(1) != stride)
    throw std::invalid_argument("wrong packed length");
  const int rows = packed.shape(0);
  Matrix<float> output({rows, n});
  {
    py::gil_scoped_release release;
    float table[mask + 1];
    for (int i = 0; i <= mask; ++i)
      table[i] = book.data()[indices[i]];
    const auto *data = packed.data();
    auto *dest = output.mutable_data();
    const unsigned low = (1u << bits) - 1;
    for (int i = 0; i < rows; ++i) {
      const auto *x = data + std::size_t(i) * stride;
      // The low ten bits of the stream supply the circular suffix.
      unsigned state = x[0] | (unsigned(x[1]) << 8);
      for (int j = n - 1; j >= 0; --j) {
        int offset = j * bits, byte = offset / 8, shift = offset % 8;
        unsigned w = x[byte];
        if (shift + bits > 8)
          w |= unsigned(x[byte + 1]) << 8;
        state = ((state << bits) | ((w >> shift) & low)) & mask;
        dest[std::size_t(i) * n + j] = table[state];
      }
    }
  }
  return output;
}
} // namespace

PYBIND11_MODULE(_wigra_trellis, m) {
  m.doc() = "Packed circular trellis for completed memory blocks.";
  m.def("encode", &encode, py::arg("x").noconvert(), py::arg("bits"),
        py::arg("span"), py::arg("book").noconvert());
  m.def("decode", &decode, py::arg("packed").noconvert(), py::arg("width"),
        py::arg("bits"), py::arg("book").noconvert());
}
