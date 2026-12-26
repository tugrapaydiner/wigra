#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace wigra {

// Fixed reduction order across builds. The independent lanes are vectorizable.
inline float dot(const float *a, const float *b, int d) {
  float s[8] = {};
  int i = 0;
  for (; i + 7 < d; i += 8)
    for (int j = 0; j < 8; ++j)
      s[j] += a[i + j] * b[i + j];
  float result =
      ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
  for (; i < d; ++i)
    result += a[i] * b[i];
  return result;
}

inline void add(float *__restrict dst, const float *__restrict src, float scale,
                int d) {
  for (int j = 0; j < d; ++j)
    dst[j] += scale * src[j];
}

template <typename T> inline size_t bytes(const std::vector<T> &a) {
  return sizeof(T) * a.capacity();
}

// Actual packed storage. Integer rows use one FP32 scale, including zero rows.
struct Codec {
  int d, bits, stride;
  bool paired = false;

  Codec(int dim, int precision) : d(dim), bits(precision) {
    if (d < 1 || d > 4096)
      throw std::invalid_argument("invalid dimension");
    if (bits != 32 && bits != 16 && bits != 8 && bits != 4)
      throw std::invalid_argument("bits must be 4, 8, 16 or 32");
    stride = (d * bits + 7) / 8 + (bits < 16 ? 4 : 0);
  }

  void pack(uint8_t *target, const float *a, bool unit = false) const {
    if (bits == 32) {
      std::memcpy(target, a, 4 * d);
      return;
    }
    if (bits == 16) {
      for (int j = 0; j < d; ++j) {
        _Float16 x = static_cast<_Float16>(a[j]);
        std::memcpy(target + 2 * j, &x, 2);
      }
      return;
    }
    int limit = bits == 8 ? 127 : 7;
    // IEEE-754 magnitude bits sort as unsigned integers. A single SIMD
    // maximum catches NaN and infinity before converting any coordinate.
    static_assert(std::numeric_limits<float>::is_iec559);
    uint32_t peak = 0;
    for (int j = 0; j < d; ++j)
      peak = std::max(peak, std::bit_cast<uint32_t>(a[j]) & 0x7fffffffu);
    if (peak >= 0x7f800000u)
      throw std::overflow_error("nonfinite factor");
    float mag = std::bit_cast<float>(peak);
    float scale = mag / limit;
    std::memcpy(target, &scale, 4);
    target += 4;
    float inv = scale > 1.e-30f ? 1 / scale : 0;
    auto quant = [&](float x) {
      return static_cast<int>(std::nearbyint(x * inv)) + limit;
    };
    if (bits == 8) {
      for (int j = 0; j < d; ++j)
        target[j] = static_cast<uint8_t>(quant(a[j]));
    } else {
      for (int j = 0; j + 1 < d; j += 2)
        target[j / 2] =
            static_cast<uint8_t>(quant(a[j]) | (quant(a[j + 1]) << 4));
      if (d % 2)
        target[d / 2] = static_cast<uint8_t>(quant(a[d - 1]));
    }
    if (unit || bits == 4) {
      // Restore unit norm for basis vectors. For 4-bit coefficients, fit
      // the scale by projection onto the integer row to prevent norm growth.
      int sum = 0;
      float cross = 0;
      for (int i = 0; i < d; ++i) {
        int q = bits == 8 ? int(target[i]) - 127
                          : int((target[i / 2] >> (4 * (i % 2))) & 15) - 7;
        sum += q * q;
        if (!unit)
          cross += q * a[i];
      }
      if (sum > 0) {
        scale = unit ? 1 / std::sqrt(static_cast<float>(sum)) : cross / sum;
        std::memcpy(target - 4, &scale, 4);
      }
    }
  }

  void unpack(float *a, const uint8_t *source) const {
    if (bits == 32) {
      std::memcpy(a, source, 4 * d);
    } else if (bits == 16) {
      for (int j = 0; j < d; ++j) {
        _Float16 x;
        std::memcpy(&x, source + 2 * j, 2);
        a[j] = x;
      }
    } else {
      float scale;
      std::memcpy(&scale, source, 4);
      source += 4;
      if (bits == 8) {
        for (int j = 0; j < d; ++j)
          a[j] = (int(source[j]) - 127) * scale;
      } else if (paired) {
        for (int i = 0; i < d / 2; ++i) {
          a[2 * i] = (int(source[i] & 15) - 7) * scale;
          a[2 * i + 1] = (int(source[i] >> 4) - 7) * scale;
        }
        if (d % 2)
          a[d - 1] = (int(source[d / 2] & 15) - 7) * scale;
      } else {
        for (int j = 0; j < d; ++j)
          a[j] = (int((source[j / 2] >> (4 * (j % 2))) & 15) - 7) * scale;
      }
    }
  }
};

} // namespace wigra
