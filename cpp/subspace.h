#pragma once
#include "dense.h"
#include "rank.h"
#include <optional>

namespace wigra {

// A core of c fixed value directions plus an adaptive complement. Moving
// into calibrated coordinates is lossless for a complete orthogonal frame.
// Only coefficients of the fixed subspace need per-stream storage.
class SubspaceMemory {
  int h, d, e, c;
  MatrixMemory core;
  std::optional<RankMemory> complement;
  std::vector<float> frame, a, b, ya, yb, scale, scratch;
  std::vector<_Float16> reflectors;

  // A product of c reflectors defines the complete basis. The scale uses
  // the stored half vector, so the map remains orthogonal in exact arithmetic.
  void transform(float *x, int head, bool inverse) {
    for (int l = 0; l < c; ++l) {
      int j = inverse ? c - 1 - l : l;
      int start = (j / 8) * 8;
      int index = head * c + j;
      const auto *r = reflectors.data() + size_t(index) * e + start;
      int n = e - start;
      for (int t = 0; t < n; ++t)
        scratch[t] = r[t];
      float s = scale[index] * dot(scratch.data(), x + start, n);
      add(x + start, scratch.data(), s, n);
    }
  }

  const float *axis(int i, int j) const {
    return frame.data() + (size_t(i) * e + j) * e;
  }

public:
  SubspaceMemory(int heads, int dim, int width, int rank, int bits,
                 std::vector<float> basis, const RankMemory *extra,
                 bool compact)
      : h(heads), d(dim), e(width), c(rank), core(h, d, c, d, bits, "gated") {
    if (e < c || e > 4096 || basis.size() != size_t(h) * (compact ? c : e) * e)
      throw std::invalid_argument("invalid orthogonal frame");
    if (compact) {
      scale.resize(h * c);
      scratch.resize(e);
      reflectors.resize(basis.size());
      for (int i = 0; i < h * c; ++i) {
        for (int j = 0; j < e; ++j) {
          size_t l = size_t(i) * e + j;
          reflectors[l] = static_cast<_Float16>(basis[l]);
          scratch[j] = reflectors[l];
        }
        float n = dot(scratch.data(), scratch.data(), e);
        scale[i] = n > 0 ? -2 / n : 0;
      }
    } else {
      frame = std::move(basis);
    }
    if (extra) {
      if (extra->heads() != h || extra->dim() != d ||
          extra->value_dim() != e - c)
        throw std::invalid_argument("invalid residual dimensions");
      complement.emplace(*extra);
      complement->reserve_offers();
    }
    a.resize(h * c);
    ya.resize(h * c);
    b.resize(h * (e - c));
    yb.resize(h * (e - c));
  }
  int heads() const { return h; }
  int dim() const { return d; }
  int value_dim() const { return e; }
  size_t state_bytes() const {
    return core.state_bytes() + (complement ? complement->state_bytes() : 0);
  }
  size_t config_bytes() const {
    return bytes(frame) + bytes(reflectors) + bytes(scale) +
           (complement ? complement->config_bytes() : 0);
  }
  size_t workspace_bytes() const {
    return bytes(scratch) + bytes(a) + bytes(ya) + bytes(b) + bytes(yb) +
           core.workspace_bytes() +
           (complement ? complement->workspace_bytes() : 0);
  }
  void reset() {
    core.reset();
    if (complement)
      complement->reset();
  }
  void step(const float *q, const float *k, const float *v, const float *alpha,
            const float *beta, float *y, int *ranks, float *loss,
            const float *decay, const float *left, const float *right) {
    for (int i = 0; i < h; ++i) {
      if (!reflectors.empty()) {
        float *z = y + i * e;
        std::copy_n(v + i * e, e, z);
        transform(z, i, false);
        std::copy_n(z, c, a.data() + i * c);
        if (e != c)
          std::copy_n(z + c, e - c, b.data() + i * (e - c));
        continue;
      }
      for (int j = 0; j < c; ++j)
        a[i * c + j] = dot(v + i * e, axis(i, j), e);
      for (int j = c; j < e; ++j)
        b[i * (e - c) + j - c] = dot(v + i * e, axis(i, j), e);
    }
    core.step(q, k, a.data(), alpha, beta, ya.data(), nullptr, nullptr, decay,
              left, right);
    if (complement) {
      complement->step(q, k, b.data(), alpha, beta, yb.data(), ranks, loss,
                       decay, left, right);
    } else {
      // A fixed-only projection still sees the current innovation on read.
      for (int i = 0; i < h; ++i) {
        float gain = (decay ? 1.f : beta[i]) * dot(q + i * d, k + i * d, d);
        for (int j = i * (e - c); j < (i + 1) * (e - c); ++j)
          yb[j] = b[j] * gain;
        if (ranks)
          ranks[i] = 0;
        if (loss)
          loss[i] = 0;
      }
    }
    std::fill_n(y, h * e, 0.f);
    for (int i = 0; i < h; ++i) {
      if (!reflectors.empty()) {
        float *z = y + i * e;
        std::copy_n(ya.data() + i * c, c, z);
        if (e != c)
          std::copy_n(yb.data() + i * (e - c), e - c, z + c);
        transform(z, i, true);
        if (ranks)
          ranks[i] += c;
        continue;
      }
      for (int j = 0; j < c; ++j)
        add(y + i * e, axis(i, j), ya[i * c + j], e);
      for (int j = c; j < e; ++j)
        add(y + i * e, axis(i, j), yb[i * (e - c) + j - c], e);
      if (ranks)
        ranks[i] += c;
    }
  }
};
} // namespace wigra
