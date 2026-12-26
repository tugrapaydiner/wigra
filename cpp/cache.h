#pragma once
#include "codec.h"
#include <limits>
#include <string>
#include <tuple>

namespace wigra {

// Low-rate symmetric scalar quantizers for normalized, isotropic keys
// and values. At four bits and above use the matrix codec.
struct VectorCode {
  int d, bits, stride;
  Codec codec;
  bool unit;

  VectorCode(int dim, int precision, bool normalized)
      : d(dim), bits(precision), codec(dim, std::max(4, precision)),
        unit(normalized) {
    if (bits != 1 && bits != 2 && bits != 4 && bits != 8 && bits != 16 &&
        bits != 32)
      throw std::invalid_argument("invalid cache precision");
    if (unit && bits != 1)
      throw std::invalid_argument("sign cache requires one bit");
    stride = bits >= 4 ? codec.stride : (unit ? 0 : 4) + (d * bits + 7) / 8;
  }

  void pack(uint8_t *dst, const float *x) const {
    if (bits >= 4)
      return codec.pack(dst, x);
    float scale = 0;
    if (!unit) {
      scale = std::sqrt(dot(x, x, d) / d);
      std::memcpy(dst, &scale, 4);
      dst += 4;
    }
    std::fill_n(dst, stride - (unit ? 0 : 4), 0);
    for (int i = 0; i < d; ++i) {
      int q = x[i] < 0;
      if (bits == 2 && std::abs(x[i]) > .9816f * scale)
        q |= 2;
      dst[i * bits / 8] |= q << (i * bits % 8);
    }
  }

  void unpack(float *x, const uint8_t *src) const {
    if (bits >= 4)
      return codec.unpack(x, src);
    float scale = 1 / std::sqrt(float(d));
    if (!unit) {
      std::memcpy(&scale, src, 4);
      src += 4;
    }
    for (int i = 0; i < d; ++i) {
      int q = src[i * bits / 8] >> (i * bits % 8);
      float level = bits == 1 ? .797885f : ((q & 2) ? 1.51042f : .452781f);
      x[i] = level * ((q & 1) ? -scale : scale);
    }
  }
};

// Append a key/value pair at a write event. Every policy includes the
// current full-precision pair in the read, then evicts and packs. The
// pooled policy competes for slots across heads, with exact code upserts.
class CacheMemory {
  struct Victim {
    float score;
    int slot;
    bool operator<(const Victim &v) const {
      return std::tie(score, slot) < std::tie(v.score, v.slot);
    }
  };
  int h, d, e, per, stride;
  float gain;
  bool sink, heavy, latest, replace, pool, hamming;
  VectorCode key, value;
  std::vector<int> counts;
  std::vector<uint8_t> storage, candidates, remove;
  std::vector<float> mass, attention, tmp, added;
  std::vector<Victim> victims;
  uint8_t *slot(int i) { return storage.data() + size_t(i) * stride; }

  // One read and one possible upsert. Query logits use cosine similarity.
  int read(int head, int begin, const float *q, const float *k, const float *v,
           bool writing, float *y) {
    const int n = counts[head];
    auto fresh = candidates.data() + head * stride;
    if (writing) {
      key.pack(fresh, k);
      value.pack(fresh + key.stride, v);
    }
    std::fill_n(y, e, 0.f);
    if (hamming) {
      // One word per address. Ties go to the most recent match.
      uint64_t query = 0, incoming = 0;
      uint8_t sign[8];
      key.pack(sign, q);
      std::memcpy(&query, sign, 8);
      if (writing)
        std::memcpy(&incoming, fresh, 8);
      int best = 65, match = -1, duplicate = -1;
      for (int j = 0; j < n; ++j) {
        uint64_t old;
        std::memcpy(&old, slot(begin + j), 8);
        if (writing && old == incoming) {
          duplicate = j;
          continue;
        }
        int cost = std::popcount(query ^ old);
        if (cost <= best) {
          best = cost;
          match = j;
        }
      }
      if (writing && std::popcount(query ^ incoming) <= best)
        std::copy_n(v, e, y);
      else if (match >= 0)
        value.unpack(y, slot(begin + match) + 8);
      return duplicate;
    }
    auto logit = [&](const float *x) {
      return gain * dot(q, x, d) / std::sqrt(std::max(dot(x, x, d), 1.e-24f));
    };
    float peak = writing ? logit(k) : -std::numeric_limits<float>::infinity();
    float new_score = peak;
    int duplicate = -1;
    for (int j = 0; j < n; ++j) {
      auto address = slot(begin + j);
      if (writing && replace && std::memcmp(fresh, address, key.stride) == 0) {
        duplicate = j;
        attention[j] = -std::numeric_limits<float>::infinity();
      } else {
        key.unpack(tmp.data(), address);
        attention[j] = logit(tmp.data());
        peak = std::max(peak, attention[j]);
      }
    }
    if (!n && !writing)
      return -1;
    float z = writing ? std::exp(new_score - peak) : 0;
    float cur = z;
    for (int j = 0; j < n; ++j) {
      attention[j] = std::exp(attention[j] - peak);
      z += attention[j];
    }
    float inv = 1 / z;
    if (writing)
      add(y, v, cur * inv, e);
    for (int j = 0; j < n; ++j) {
      int idx = begin + j;
      float p = attention[j] * inv;
      if (heavy)
        mass[idx] = (pool ? .98f : 1.f) * mass[idx] + p;
      if (!p)
        continue;
      value.unpack(tmp.data(), slot(idx) + key.stride);
      add(y, tmp.data(), p, e);
    }
    added[head] = cur * inv;
    return duplicate;
  }

  void commit(const float *beta) {
    // Compact all donors before expanding. The layout is always grouped
    // by head and chronological within each head.
    int src = 0, dst = 0;
    for (int i = 0; i < h; ++i) {
      int start = dst;
      for (int j = 0; j < counts[i]; ++j, ++src) {
        if (remove[src])
          continue;
        if (dst != src) {
          std::memmove(slot(dst), slot(src), stride);
          if (heavy)
            mass[dst] = mass[src];
        }
        ++dst;
      }
      counts[i] = dst - start;
    }
    int end = dst;
    for (int i = 0; i < h; ++i)
      end += beta[i] > 0;
    for (int i = h - 1; i >= 0; --i) {
      int n = counts[i];
      bool insert = beta[i] > 0;
      dst -= n;
      end -= n + insert;
      if (n && end != dst) {
        std::memmove(slot(end), slot(dst), size_t(n) * stride);
        if (heavy)
          std::memmove(mass.data() + end, mass.data() + dst, size_t(n) * 4);
      }
      if (insert) {
        std::memcpy(slot(end + n), candidates.data() + i * stride, stride);
        if (heavy)
          mass[end + n] = added[i];
        ++counts[i];
      }
    }
  }

public:
  CacheMemory(int heads, int dim, int width, int size, int bits,
              const std::string &policy, float temperature)
      : h(heads), d(dim), e(width), per(size), gain(temperature),
        sink(policy == "sink"), heavy(policy == "heavy" || policy == "pool"),
        latest(policy == "tova"),
        replace(policy == "map" || policy == "sign" || policy == "hamming" ||
                policy == "pool"),
        pool(policy == "pool"), hamming(policy == "hamming"),
        key(d, bits, policy == "sign" || hamming),
        value(e, bits, policy == "sign" || hamming) {
    if (hamming && d != 64)
      throw std::invalid_argument("Hamming addresses are 64 bits");
    stride = key.stride + value.stride;
    if (h < 1 || h > 1024 || per < 1 || !(gain > 0 && gain <= 1024) ||
        static_cast<int64_t>(h) * per * (stride + 4) > 800000000)
      throw std::invalid_argument("invalid cache dimensions");
    if (!sink && !heavy && !latest && !replace && policy != "fifo")
      throw std::invalid_argument("unknown cache policy");
    int total = h * per;
    storage.resize(size_t(total) * stride);
    counts.resize(h);
    if (heavy)
      mass.resize(total);
    candidates.resize(h * stride);
    remove.resize(total);
    if (!hamming) {
      attention.resize(pool ? total : per);
      tmp.resize(std::max(d, e));
      added.resize(h);
    }
    if (pool)
      victims.reserve(total);
  }
  void paired_unpack(bool on) { key.codec.paired = value.codec.paired = on; }
  int heads() const { return h; }
  int dim() const { return d; }
  int value_dim() const { return e; }
  size_t state_bytes() const {
    return bytes(counts) + bytes(storage) + bytes(mass);
  }
  size_t config_bytes() const { return 0; }
  size_t workspace_bytes() const {
    return bytes(candidates) + bytes(remove) + bytes(attention) + bytes(tmp) +
           bytes(added) + bytes(victims);
  }
  void reset() { std::fill(counts.begin(), counts.end(), 0); }

  void step(const float *q, const float *k, const float *v, const float *,
            const float *beta, float *y, int *rank, float *loss,
            const float *decay, const float *, const float *) {
    if (decay)
      throw std::invalid_argument(
          "an attention cache cannot apply matrix transitions");
    int start = 0, total = 0;
    victims.clear();
    std::fill(remove.begin(), remove.end(), 0);
    for (int i = 0; i < h; ++i) {
      int n = counts[i];
      bool writing = beta[i] > 0;
      int drop =
          read(i, start, q + i * d, k + i * d, v + i * e, writing, y + i * e);
      if (pool) {
        // Protect one old entry when no write arrives in this head.
        for (int j = 0; j < n - (!writing); ++j)
          if (j != drop)
            victims.push_back({mass[start + j], start + j});
      } else if (writing && n == per && drop < 0) {
        drop = sink ? std::min(n - 1, 4) : 0;
        if (heavy) {
          int count = std::max(1, n - n / 5);
          auto first = mass.begin() + start;
          drop = std::min_element(first, first + count) - first;
        } else if (latest) {
          drop = std::min_element(attention.begin(), attention.begin() + n) -
                 attention.begin();
        }
      }
      if (drop >= 0)
        remove[start + drop] = 1;
      total += n + writing - (drop >= 0);
      start += n;
    }
    int excess = total - h * per;
    if (excess > 0) {
      if (excess > static_cast<int>(victims.size()))
        throw std::logic_error("infeasible cache");
      if (excess < static_cast<int>(victims.size()))
        std::nth_element(victims.begin(), victims.begin() + excess,
                         victims.end());
      for (int j = 0; j < excess; ++j)
        remove[victims[j].slot] = 1;
    }
    commit(beta);
    if (rank)
      std::copy(counts.begin(), counts.end(), rank);
    if (loss)
      std::fill_n(loss, h, 0.f);
  }
};
} // namespace wigra
