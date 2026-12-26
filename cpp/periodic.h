#pragma once
#include <memory>
#include <tuple>

#include "codec.h"

namespace wigra {

// Channel-aligned symmetric rounding with a charged write buffer. Each
// packed group spans consecutive key coordinates of one value column.
// The transition buffer stores an affine write in FP16, including decay.
class PeriodicMemory {
  int h, d, e, bits, group, period, block, size, filled = 0;
  std::vector<uint8_t> store;
  std::vector<_Float16> buffer;

  struct Workspace {
    std::vector<float> writes, column;
  };
  std::shared_ptr<Workspace> ws = std::make_shared<Workspace>();

  void quantize(uint8_t *dst, const float *x) const {
    int limit = (1 << (bits - 1)) - 1;
    float peak = 0;
    for (int j = 0; j < group; ++j) {
      if (!std::isfinite(x[j]))
        throw std::overflow_error("nonfinite matrix state");
      peak = std::max(peak, std::abs(x[j]));
    }
    _Float16 scale = static_cast<_Float16>(peak / limit);
    if (!std::isfinite(float(scale)))
      throw std::overflow_error("matrix scale overflow");
    std::memcpy(dst, &scale, 2);
    float inv = peak > 0 ? limit / peak : 0;
    auto code = [&](float a) {
      return static_cast<uint8_t>(int(std::nearbyint(a * inv)) + limit);
    };
    if (bits == 8) {
      for (int j = 0; j < group; ++j)
        dst[2 + j] = code(x[j]);
    } else {
      for (int j = 0; j < group; j += 2)
        dst[2 + j / 2] = code(x[j]) | (code(x[j + 1]) << 4);
    }
  }

  void decode(float *y, const uint8_t *src) const {
    _Float16 step;
    std::memcpy(&step, src, 2);
    float scale = step;
    if (bits == 8) {
      for (int j = 0; j < group; ++j)
        y[j] = scale * (int(src[2 + j]) - 127);
    } else {
      for (int j = 0; j < group; j += 2) {
        int word = src[2 + j / 2];
        y[j] = scale * ((word & 15) - 7);
        y[j + 1] = scale * ((word >> 4) - 7);
      }
    }
  }

public:
  PeriodicMemory(int heads, int dim, int values, int precision, int width,
                 int interval)
      : h(heads), d(dim), e(values), bits(precision), group(width),
        period(interval) {
    if (h <= 0 || h > 1024 || d <= 0 || d > 4096 || e <= 0 || e > 4096 ||
        group < 2 || group % 2 || d % group || (bits != 4 && bits != 8) ||
        period < 1 || period > 32)
      throw std::invalid_argument("invalid periodic state dimensions");
    block = group * bits / 8 + 2;
    size = 4 * d + e;
    size_t bytes = size_t(h) * e * (d / group) * block;
    size_t pending = size_t(h) * (period - 1) * size;
    if (bytes + pending * 2 > 800000000)
      throw std::invalid_argument("periodic state too large");
    store.resize(bytes);
    buffer.resize(pending);
    ws->column.resize(d);
    ws->writes.resize(size * period);
  }

  bool share_workspace(const PeriodicMemory &other) {
    if (std::tie(h, d, e, period) !=
        std::tie(other.h, other.d, other.e, other.period))
      return false;
    ws = other.ws;
    return true;
  }
  int heads() const { return h; }
  int dim() const { return d; }
  int value_dim() const { return e; }
  size_t state_bytes() const {
    return bytes(store) + bytes(buffer) + (period > 1 ? sizeof(filled) : 0);
  }
  size_t config_bytes() const { return 0; }
  size_t workspace_bytes() const {
    return bytes(ws->writes) + bytes(ws->column);
  }
  void reset() {
    filled = 0;
    std::fill(store.begin(), store.end(), 0);
  }

  void step(const float *q, const float *k, const float *v, const float *alpha,
            const float *beta, float *y, int *rank, float *loss,
            const float *decay, const float *left, const float *right) {
    const bool flush = filled + 1 == period;
    for (int i = 0; i < h; ++i) {
      size_t base = size_t(i) * (period - 1) * size;
      for (int j = 0; j < filled * size; ++j)
        ws->writes[j] = buffer[base + j];
      float *cur = ws->writes.data() + filled * size;
      for (int j = 0; j < d; ++j) {
        int a = i * d + j;
        cur[j] = decay ? decay[a] : alpha[i];
        cur[j + d] = decay ? left[a] : -alpha[i] * beta[i] * k[a];
        cur[j + 2 * d] = decay ? right[a] : k[a];
        cur[j + 3 * d] = decay ? k[a] : beta[i] * k[a];
      }
      std::copy_n(v + i * e, e, cur + 4 * d);
      for (int c = 0; c < e; ++c) {
        auto src = store.data() + size_t(i * e + c) * (d / group) * block;
        for (int j = 0; j < d; j += group)
          decode(ws->column.data() + j, src + (j / group) * block);
        for (int t = 0; t <= filled; ++t) {
          const float *u = ws->writes.data() + t * size;
          float pred = dot(ws->column.data(), u + 2 * d, d);
          float val = u[4 * d + c];
          for (int j = 0; j < d; ++j)
            ws->column[j] =
                ws->column[j] * u[j] + pred * u[j + d] + u[j + 3 * d] * val;
        }
        y[i * e + c] = dot(q + i * d, ws->column.data(), d);
        if (flush)
          for (int j = 0; j < d; j += group)
            quantize(src + (j / group) * block, ws->column.data() + j);
      }
      if (!flush)
        for (int j = 0; j < size; ++j)
          buffer[base + filled * size + j] = static_cast<_Float16>(cur[j]);
      if (rank)
        rank[i] = std::min(d, e);
      if (loss)
        loss[i] = 0;
    }
    filled = flush ? 0 : filled + 1;
  }
};
} // namespace wigra
