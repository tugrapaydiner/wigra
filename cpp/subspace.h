#pragma once
#include "dense.h"
#include "rank.h"
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>

namespace wigra {

// A core of c fixed value directions plus an adaptive complement. Moving
// into calibrated coordinates is lossless for a complete orthogonal frame.
// Only coefficients of the fixed subspace need per-stream storage.
class SubspaceMemory {
  int h, d, e, c;
  MatrixMemory core;
  std::optional<RankMemory> complement;
  std::vector<float> frame, scale;
  struct Workspace {
    std::vector<float> a, b, ya, yb, scratch;
  };
  std::shared_ptr<Workspace> ws = std::make_shared<Workspace>();
  std::vector<_Float16> reflectors;
  std::vector<float> regression, gain, dc;
  float epsilon = 0;

  // All inputs to this predictor, including the current untruncated read,
  // are available before any allocation decision is made for this token.
  float importance(int i, const float *q, const float *k, const float *v,
                   const float *decay, const float *left,
                   const float *gate) const {
    const float *data = regression.data() + 8 * i;
    q += i * d;
    k += i * d;
    v += i * e;
    decay += i * d;
    left += i * d;
    gate += i * e;
    const float *one = dc.data() + i * e;
    const float *a0 = ws->ya.data() + i * c;
    const float *b0 = ws->yb.data() + i * (e - c);
    float avg = (dot(one, a0, c) + dot(one + c, b0, e - c)) / e;
    float power = (dot(a0, a0, c) + dot(b0, b0, e - c)) / e;
    float fade = 0, response = 0;
    for (int j = 0; j < d; ++j)
      fade += 1 - decay[j];
    for (int j = 0; j < e; ++j)
      response += gate[j] * gate[j] * gain[i * e + j];
    const float x[] = {dot(q, q, d) / d,
                       dot(k, k, d) / d,
                       dot(v, v, e) / e,
                       fade / d,
                       dot(left, left, d) / d,
                       response / e,
                       std::max(0.f, power - avg * avg) + epsilon};
    double z = data[7];
    for (int j = 0; j < 7; ++j)
      z += data[j] * std::log(std::max(x[j], 1.e-15f));
    return std::exp(std::clamp(z, -2., 2.));
  }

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
        ws->scratch[t] = r[t];
      float s = scale[index] * dot(ws->scratch.data(), x + start, n);
      add(x + start, ws->scratch.data(), s, n);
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
      ws->scratch.resize(e);
      reflectors.resize(basis.size());
      for (int i = 0; i < h * c; ++i) {
        for (int j = 0; j < e; ++j) {
          size_t l = size_t(i) * e + j;
          reflectors[l] = static_cast<_Float16>(basis[l]);
          ws->scratch[j] = reflectors[l];
        }
        float n = dot(ws->scratch.data(), ws->scratch.data(), e);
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
    ws->a.resize(h * c);
    ws->ya.resize(h * c);
    ws->b.resize(h * (e - c));
    ws->yb.resize(h * (e - c));
  }
  void set_forecast(std::vector<float> model, std::vector<float> weights,
                    float eps) {
    if (!complement || model.size() != size_t(h) * 8 ||
        weights.size() != size_t(h) * e || !(eps > 0 && std::isfinite(eps)) ||
        !std::all_of(model.begin(), model.end(),
                     [](float x) { return std::isfinite(x); }) ||
        !std::all_of(weights.begin(), weights.end(),
                     [](float x) { return x >= 0 && std::isfinite(x); }))
      throw std::invalid_argument("invalid read sensitivity model");
    regression = std::move(model);
    gain = std::move(weights);
    epsilon = eps;
    dc.assign(h * e, 1.f);
    for (int i = 0; i < h; ++i) {
      if (!reflectors.empty())
        transform(dc.data() + i * e, i, false);
      else
        for (int j = 0; j < e; ++j)
          dc[i * e + j] = std::accumulate(axis(i, j), axis(i, j) + e, 0.f);
    }
  }
  // Borrow only the active prefix of the packed pool. The language
  // binding copies these views before any subsequent write can run.
  auto state8() const {
    if (!complement || core.codec.bits != 8 || complement->key.bits != 8)
      throw std::invalid_argument("expected an INT8 core and complement");
    const auto &r = *complement;
    size_t used = std::accumulate(r.counts.begin(), r.counts.end(), size_t{0});
    return std::tuple{std::span(core.store), std::span(r.counts),
                      std::span(r.storage).first(used * r.stride)};
  }
  bool uses_gate() const { return !regression.empty(); }
  bool share_workspace(const SubspaceMemory &other) {
    if (std::tie(h, d, e, c) != std::tie(other.h, other.d, other.e, other.c))
      return false;
    if (ws->scratch.size() != other.ws->scratch.size() ||
        bool(complement) != bool(other.complement))
      return false;
    if (complement && !complement->share_workspace(*other.complement))
      return false;
    if (!core.share_workspace(other.core))
      throw std::logic_error("incompatible core");
    ws = other.ws;
    return true;
  }
  int heads() const { return h; }
  int dim() const { return d; }
  int value_dim() const { return e; }
  size_t state_bytes() const {
    return core.state_bytes() + (complement ? complement->state_bytes() : 0);
  }
  size_t config_bytes() const {
    return bytes(frame) + bytes(reflectors) + bytes(scale) + bytes(regression) +
           bytes(gain) + bytes(dc) + (uses_gate() ? sizeof(epsilon) : 0) +
           (complement ? complement->config_bytes() : 0);
  }
  size_t workspace_bytes() const {
    return bytes(ws->scratch) + bytes(ws->a) + bytes(ws->ya) + bytes(ws->b) +
           bytes(ws->yb) + core.workspace_bytes() +
           (complement ? complement->workspace_bytes() : 0);
  }
  void reset() {
    core.reset();
    if (complement)
      complement->reset();
  }
  void step(const float *q, const float *k, const float *v, const float *alpha,
            const float *beta, float *y, int *ranks, float *loss,
            const float *decay, const float *left, const float *right,
            const float *gate = nullptr) {
    if (uses_gate() != (gate != nullptr) || (gate && !decay))
      throw std::invalid_argument(
          "forecast requires a gate with the affine input");
    for (int i = 0; i < h; ++i) {
      if (!reflectors.empty()) {
        float *z = y + i * e;
        std::copy_n(v + i * e, e, z);
        transform(z, i, false);
        std::copy_n(z, c, ws->a.data() + i * c);
        if (e != c)
          std::copy_n(z + c, e - c, ws->b.data() + i * (e - c));
        continue;
      }
      for (int j = 0; j < c; ++j)
        ws->a[i * c + j] = dot(v + i * e, axis(i, j), e);
      for (int j = c; j < e; ++j)
        ws->b[i * (e - c) + j - c] = dot(v + i * e, axis(i, j), e);
    }
    core.step(q, k, ws->a.data(), alpha, beta, ws->ya.data(), nullptr, nullptr,
              decay, left, right);
    if (complement) {
      auto forecast = [&](int i) {
        return gate ? importance(i, q, k, v, decay, left, gate) : 1.f;
      };
      complement->step(q, k, ws->b.data(), alpha, beta, ws->yb.data(), ranks,
                       loss, decay, left, right, forecast);
    } else {
      // A fixed-only projection still sees the current innovation on read.
      for (int i = 0; i < h; ++i) {
        float gain = (decay ? 1.f : beta[i]) * dot(q + i * d, k + i * d, d);
        for (int j = i * (e - c); j < (i + 1) * (e - c); ++j)
          ws->yb[j] = ws->b[j] * gain;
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
        std::copy_n(ws->ya.data() + i * c, c, z);
        if (e != c)
          std::copy_n(ws->yb.data() + i * (e - c), e - c, z + c);
        transform(z, i, true);
        if (ranks)
          ranks[i] += c;
        continue;
      }
      for (int j = 0; j < c; ++j)
        add(y + i * e, axis(i, j), ws->ya[i * c + j], e);
      for (int j = c; j < e; ++j)
        add(y + i * e, axis(i, j), ws->yb[i * (e - c) + j - c], e);
      if (ranks)
        ranks[i] += c;
    }
  }
};
} // namespace wigra
