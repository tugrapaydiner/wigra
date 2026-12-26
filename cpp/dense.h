#pragma once
#include "codec.h"
#include <memory>
#include <string>
#include <tuple>

namespace wigra {

// Each value coordinate owns one (possibly packed) row along the key axis.
// Quantization occurs after the current read, just like rank reduction.
class MatrixMemory {
  friend class SubspaceMemory;
  int h, d, e, width;
  Codec codec;
  bool ia, additive, ungated;
  std::vector<uint8_t> store;
  std::vector<float> diagonal;
  struct Workspace {
    std::vector<float> row, direction, key, query;
  };
  std::shared_ptr<Workspace> ws = std::make_shared<Workspace>();

  void prepare(int head, const float *q, const float *k) {
    auto normalize = [&](float *dst, const float *a) {
      float z =
          width == d ? 1.f : 1 / std::sqrt(std::max(dot(a, a, width), 1.e-20f));
      for (int j = 0; j < width; ++j)
        dst[j] = a[j] * z;
    };
    normalize(ws->query.data(), q);
    normalize(ws->key.data(), k);
    if (ia) {
      float *diag = diagonal.data() + head * width;
      for (int j = 0; j < width; ++j)
        ws->direction[j] = ws->key[j] / diag[j];
      float gain =
          1 /
          std::max(dot(ws->direction.data(), ws->key.data(), width), 1.e-20f);
      for (int j = 0; j < width; ++j) {
        ws->direction[j] *= gain;
        diag[j] += ws->key[j] * ws->key[j];
      }
    }
  }

public:
  MatrixMemory(int heads, int dim, int vdim, int size, int bits,
               const std::string &policy)
      : h(heads), d(dim), e(vdim), width(size), codec(size, bits),
        ia(policy == "ia"), additive(policy == "hebb"),
        ungated(policy == "delta" || ia) {
    if (h < 1 || h > 1024 || d < width || d > 4096 || e <= 0 || e > 4096 ||
        static_cast<int64_t>(h) * e * codec.stride > 800000000)
      throw std::invalid_argument("invalid matrix dimensions");
    if (!ungated && !additive && policy != "gated")
      throw std::invalid_argument("unknown matrix policy");
    store.resize(h * e * codec.stride);
    ws->row.resize(width);
    ws->key.resize(width);
    ws->query.resize(width);
    if (ia) {
      diagonal.assign(h * width, 1.f);
      ws->direction.resize(width);
    }
  }

  bool share_workspace(const MatrixMemory &other) {
    if (std::tie(h, d, e, width, ia) !=
        std::tie(other.h, other.d, other.e, other.width, other.ia))
      return false;
    ws = other.ws;
    return true;
  }
  void paired_unpack(bool on) { codec.paired = on; }
  int heads() const { return h; }
  int dim() const { return d; }
  int value_dim() const { return e; }
  size_t state_bytes() const { return bytes(store) + bytes(diagonal); }
  size_t config_bytes() const { return 0; }
  size_t workspace_bytes() const {
    return bytes(ws->row) + bytes(ws->key) + bytes(ws->query) +
           bytes(ws->direction);
  }
  void reset() {
    std::fill(store.begin(), store.end(), 0);
    std::fill(diagonal.begin(), diagonal.end(), 1);
  }

  void step(const float *q, const float *k, const float *v, const float *alpha,
            const float *beta, float *y, int *widths, float *loss,
            const float *decay, const float *left, const float *right) {
    if (decay && (width != d || ia || ungated || additive))
      throw std::invalid_argument(
          "affine transitions require a full-width matrix");
    for (int i = 0; i < h; ++i) {
      prepare(i, q + i * d, k + i * d);
      auto update = ia ? ws->direction.data() : ws->key.data();
      for (int j = 0; j < e; ++j) {
        auto data = store.data() + (i * e + j) * codec.stride;
        codec.unpack(ws->row.data(), data);
        float value = v[i * e + j];
        if (decay) {
          float p = dot(ws->row.data(), right + i * d, d);
          for (int l = 0; l < d; ++l)
            ws->row[l] = decay[i * d + l] * ws->row[l] + left[i * d + l] * p +
                         ws->key[l] * value;
        } else {
          float a = ungated ? 1.f : alpha[i];
          float delta =
              beta[i] * (value - (additive ? 0.f
                                           : a * dot(ws->key.data(),
                                                     ws->row.data(), width)));
          for (int l = 0; l < width; ++l)
            ws->row[l] = a * ws->row[l] + delta * update[l];
        }
        y[i * e + j] = dot(ws->query.data(), ws->row.data(), width);
        codec.pack(data, ws->row.data());
      }
      if (widths)
        widths[i] = width;
      if (loss)
        loss[i] = 0;
    }
  }
};
} // namespace wigra
