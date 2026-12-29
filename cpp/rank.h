#pragma once
#include "codec.h"
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>

namespace wigra {

struct Offer {
  float cost;
  int head;
  uint8_t order;
  bool deferred;
  bool operator<(const Offer &o) const {
    return std::tie(deferred, cost, head, order) <
           std::tie(o.deferred, o.cost, o.head, o.order);
  }
};

struct Plan {
  int n = 0, drops = 0, rotate = -1, discard = -1;
  float c = 1, s = 0, first = 0, second = 0;
};

// One batch element, attention layer and recurrent pool. State is packed
// contiguously by head. Candidate factors live only in the token workspace.
class RankMemory {
  int h, d, e, capacity, lower, upper;
  Codec key, value;
  int stride, pivots;
  bool fixed;
  float relative, anchor, friction;
  std::vector<uint8_t> storage;
  std::vector<int> counts;
  std::vector<float> priority, metric;
  std::vector<int> quotas;

  struct Workspace {
    std::vector<uint8_t> staged, touched;
    std::vector<int> changed;
    std::vector<float> factors, energy, residual;
    std::vector<Offer> offers;
    std::vector<Plan> plans;
  };
  std::shared_ptr<Workspace> ws = std::make_shared<Workspace>();

  float *x(int i) { return ws->factors.data() + (d + e) * i; }
  float *u(int i) { return x(i) + d; }
  uint8_t *slot(int i) { return storage.data() + stride * i; }

  float weighted(int head, const float *a, const float *b) const {
    if (metric.empty())
      return dot(a, b, d);
    const float *w = metric.data() + head * d;
    float partial[8] = {};
    int j = 0;
    for (; j + 7 < d; j += 8)
      for (int l = 0; l < 8; ++l)
        partial[l] += a[j + l] * b[j + l] * w[j + l];
    float total = std::accumulate(partial, partial + 8, 0.f);
    for (; j < d; ++j)
      total += a[j] * b[j] * w[j];
    return total;
  }

  float pivot(Plan &p, int head, int r) {
    // Solve each symmetric 2x2 problem. Compute the small
    // eigenvalue as det/lambda_max to avoid cancellation.
    double best = std::numeric_limits<double>::infinity();
    double cosine = 1, sine = 0;
    for (int j = 0; j < r; ++j) {
      double a = ws->energy[j], b = ws->energy[r];
      double cross = weighted(head, x(j), x(r));
      double diff = a - b, gap = std::sqrt(diff * diff + 4 * cross * cross);
      double hi = (a + b + gap) / 2;
      double lo = hi > 0 ? std::max(0., (a * b - cross * cross) / hi) : 0.;
      if (lo < best) {
        p.rotate = j;
        best = lo;
        if (cross == 0) {
          cosine = a >= b;
          sine = a < b;
        } else {
          cosine = a >= b ? diff + gap : 2 * cross;
          sine = a >= b ? 2 * cross : gap - diff;
        }
      }
    }
    double inv = 1 / std::sqrt(cosine * cosine + sine * sine);
    p.c = static_cast<float>(cosine * inv);
    p.s = static_cast<float>(sine * inv);
    const float cost = static_cast<float>(best);
    ws->energy[p.rotate] =
        std::max(cost, ws->energy[p.rotate] + ws->energy[r] - cost);
    return cost;
  }

  void normalize(float *incumbent) {
    // Preserve the outer product while restoring unit norm.
    float mag = std::sqrt(dot(incumbent + d, incumbent + d, e));
    if (mag > 1.e-12f) {
      float inv = 1 / mag;
      for (int j = 0; j < d; ++j)
        incumbent[j] *= mag;
      for (int j = 0; j < e; ++j)
        incumbent[j + d] *= inv;
    }
  }

  // Move the discarded direction through several planes. The full-width
  // alternative is already packed. Only changed columns need staging.
  float refine(int head, int r) {
    int *indices = ws->changed.data() + head * pivots;
    std::fill_n(indices, pivots, -1);
    int count = 0;
    for (int k = 0; k < pivots; ++k) {
      Plan p;
      const float old = ws->energy[r];
      const float loss = pivot(p, head, r);
      ws->energy[r] = loss;
      if (!ws->touched[p.rotate]) {
        indices[count++] = p.rotate;
        ws->touched[p.rotate] = 1;
      }
      float *incumbent = x(p.rotate);
      float *residual = x(r);
      for (int j = 0; j < d + e; ++j) {
        const float u = incumbent[j], v = residual[j];
        incumbent[j] = p.c * u + p.s * v;
        residual[j] = p.c * v - p.s * u;
      }
      if (r == 1 || loss == 0 || (k > 0 && loss >= .999999f * old))
        break;
    }
    for (int k = 0; k < count; ++k) {
      const int i = indices[k];
      normalize(x(i));
      pack(ws->staged.data() + (head + (k + 1) * h) * stride, i);
      ws->touched[i] = 0;
    }
    return ws->energy[r];
  }

  void plan(Plan &p, int head, int r) {
    int n = p.n;
    // Protect every established floor slot. If too many cold heads
    // activate at once, defer only the admissions that cannot fit.
    const int minimum = std::min(lower, r);
    if (n <= minimum || (fixed && n <= quotas[head]))
      return;
    float total = 0;
    for (int i = 0; i < n; ++i) {
      auto a = x(i);
      ws->energy[i] = weighted(head, a, a);
      total += ws->energy[i];
    }
    if (!std::isfinite(total))
      throw std::overflow_error("nonfinite update");
    int m = 0;
    float costs[2] = {};
    if (n > r && r) {
      costs[m++] = pivots > 1 ? refine(head, r) : pivot(p, head, r);
      --n;
    }
    if (n > minimum) {
      p.discard = static_cast<int>(
          std::min_element(ws->energy.begin(), ws->energy.begin() + n) -
          ws->energy.begin());
      costs[m++] = ws->energy[p.discard];
    }
    p.first = costs[0];
    p.second = costs[1];
    if (fixed) {
      p.drops = p.n - quotas[head];
      return;
    }
    float scale = priority[head];
    if (relative != 0) {
      float denom = std::max(total, 1.e-20f);
      scale /= relative == 1 ? denom : std::pow(denom, relative);
    }
    if (anchor > 0) {
      // A multiplicative prior shrinks the allocation toward fitted quotas
      // without making any column mandatory beyond the floor.
      float ratio = (quotas[head] + .5f) / (r + .5f);
      scale *= anchor == 1 ? ratio : std::pow(ratio, anchor);
    }
    if (!std::isfinite(scale))
      throw std::overflow_error("nonfinite forecast");
    p.drops = std::max(0, p.n - upper);
    costs[1] = std::max(costs[0], costs[1]);
    for (int i = p.drops; i < m; ++i)
      ws->offers.push_back({costs[i] * scale * (p.n - i <= r ? friction : 1.f),
                            head, static_cast<uint8_t>(i), p.n <= lower});
  }

  // Reads see the current write before rank reduction.
  int expand(int src, int r, const float *q, const float *k, const float *v,
             float alpha, float beta, float *y, const float *decay,
             const float *left, const float *right) {
    float *w = ws->residual.data();
    std::copy_n(v, e, w);
    std::fill_n(y, e, 0.f);
    for (int i = 0; i < r; ++i) {
      const uint8_t *data = slot(src + i);
      key.unpack(x(i), data);
      value.unpack(u(i), data + key.stride);
    }
    float kk = dot(k, k, d);
    bool writing = beta > 0 && kk > 0;
    if (writing) {
      for (int i = 0; i < r; ++i) {
        const float *axis = u(i);
        ws->energy[i] = dot(axis, v, e);
        add(w, axis, -ws->energy[i], e);
      }
      for (int i = 0; i < r; ++i) {
        const float *axis = u(i);
        float inc = dot(axis, w, e);
        ws->energy[i] += inc;
        add(w, axis, -inc, e);
      }
    }
    for (int i = 0; i < r; ++i) {
      auto a = x(i);
      if (decay) {
        const float projection = dot(a, right, d);
        const float write = writing ? ws->energy[i] : 0;
        for (int j = 0; j < d; ++j)
          a[j] = decay[j] * a[j] + projection * left[j] + write * k[j];
      } else {
        float delta =
            writing ? beta * (ws->energy[i] - alpha * dot(a, k, d)) : 0;
        for (int j = 0; j < d; ++j)
          a[j] = alpha * a[j] + delta * k[j];
      }
      add(y, u(i), dot(a, q, d), e);
    }
    if (writing) {
      float rho2 = dot(w, w, e);
      float magnitude = beta * std::sqrt(rho2);
      add(y, w, beta * dot(k, q, d), e);
      if (r < e && rho2 > 1.e-12f * dot(v, v, e)) {
        auto a = x(r), axis = u(r);
        float inv = 1 / std::sqrt(rho2);
        for (int j = 0; j < d; ++j)
          a[j] = magnitude * k[j];
        for (int j = 0; j < e; ++j)
          axis[j] = inv * w[j];
        ++r;
      }
    }
    return r;
  }

  void pack(uint8_t *dst, int i) {
    key.pack(dst, x(i));
    value.pack(dst + key.stride, u(i), true);
  }

  // Keep resident values packed. Stage the innovation and rotated
  // replacements until the allocation is known.
  void stage(const Plan &p, int head, int src) {
    const int r = counts[head];
    for (int j = 0; j < r; ++j)
      key.pack(slot(src + j), x(j));
    if (p.n == r)
      return;
    if (!fixed || !p.drops)
      pack(ws->staged.data() + head * stride, r);
    if (p.rotate < 0)
      return;
    auto incumbent = x(p.rotate), innovation = x(r);
    for (int j = 0; j < d + e; ++j)
      incumbent[j] = p.c * incumbent[j] + p.s * innovation[j];
    normalize(incumbent);
    pack(ws->staged.data() + (head + h) * stride, p.rotate);
  }

  // First compact donors to the left, then expand recipients to the right.
  // Both passes are overlap-safe even for a completely full pool.
  void commit(int total) {
    int src = 0, kept = 0;
    for (int i = 0; i < h; ++i) {
      const Plan &p = ws->plans[i];
      int r = counts[i], size = std::min(r, p.n - p.drops);
      if (pivots > 1 && p.drops && r && p.n > r) {
        for (int k = 0; k < pivots; ++k) {
          int col = ws->changed[i * pivots + k];
          if (col < 0)
            break;
          std::memcpy(slot(src + col),
                      ws->staged.data() + (i + (k + 1) * h) * stride, stride);
        }
      } else if (p.drops && p.rotate >= 0)
        std::memcpy(slot(src + p.rotate), ws->staged.data() + (i + h) * stride,
                    stride);
      if (size < r) {
        int drop = p.discard;
        if (drop < 0 || drop >= r)
          throw std::logic_error("invalid donation");
        if (drop != r - 1)
          std::memmove(slot(src + drop), slot(src + drop + 1),
                       size_t(r - drop - 1) * stride);
      }
      if (size && kept != src)
        std::memmove(slot(kept), slot(src), size_t(size) * stride);
      src += r;
      counts[i] = size;
      kept += size;
    }
    for (int i = h - 1; i >= 0; --i) {
      int n = ws->plans[i].n - ws->plans[i].drops;
      int r = counts[i];
      kept -= r;
      total -= n;
      if (r && total != kept)
        std::memmove(slot(total), slot(kept), size_t(r) * stride);
      if (n > r)
        std::memcpy(slot(total + r), ws->staged.data() + i * stride, stride);
      counts[i] = n;
    }
  }

public:
  RankMemory(int heads, int dim, int vdim, int ranks, int bits,
             const std::string &policy, int floor, int cap, float power,
             std::vector<float> weights, std::vector<int> limits,
             std::vector<float> diagonal, float strength, float hold,
             int steps = 1)
      : h(heads), d(dim), e(vdim), capacity(ranks), lower(floor), upper(cap),
        key(dim, bits), value(vdim, bits), stride(key.stride + value.stride),
        pivots(steps), fixed(policy == "fixed"), relative(power),
        anchor(strength), friction(hold), priority(std::move(weights)),
        metric(std::move(diagonal)), quotas(std::move(limits)) {
    if (h <= 0 || h > 1024 || d <= 0 || d > 4096 || lower < 0 || upper < 1 ||
        upper > std::min(d, e) || lower > upper || ranks < 1 ||
        ranks < lower * h || ranks > upper * h ||
        (static_cast<int64_t>(ranks) + h) * (d + e) > 200000000)
      throw std::invalid_argument("invalid dimensions or rank limits");
    if (pivots < 1 || pivots > 16)
      throw std::invalid_argument("pivots must be in [1,16]");
    if (!fixed && policy != "wigra")
      throw std::invalid_argument("unknown allocation policy");
    if (!(power >= 0 && power <= 1))
      throw std::invalid_argument("relative must be in [0,1]");
    if (!metric.empty() &&
        (int(metric.size()) != h * d ||
         !std::all_of(metric.begin(), metric.end(),
                      [](float a) { return a > 0 && std::isfinite(a); })))
      throw std::invalid_argument("expected a positive diagonal per head");
    if (!(anchor >= 0 && anchor <= 8 && friction >= 1 && friction <= 1000) ||
        (anchor > 0 && (fixed || quotas.empty())))
      throw std::invalid_argument("invalid quota strength or transfer cost");
    if (priority.empty())
      priority.assign(h, 1);
    if (int(priority.size()) != h ||
        !std::all_of(priority.begin(), priority.end(),
                     [](float a) { return std::isfinite(a) && a > 0; }))
      throw std::invalid_argument("one positive weight required per head");
    if (quotas.empty() && fixed)
      for (int i = 0; i < h; ++i)
        quotas.push_back(ranks / h + (i < ranks % h));
    if (!quotas.empty() &&
        ((!fixed && anchor == 0) || int(quotas.size()) != h ||
         !std::all_of(quotas.begin(), quotas.end(),
                      [&](int r) { return r >= floor && r <= cap; }) ||
         std::accumulate(quotas.begin(), quotas.end(), 0) != ranks))
      throw std::invalid_argument("invalid fixed quotas");
    storage.resize(size_t(stride) * capacity);
    counts.resize(h);
    ws->factors.resize((d + e) * (std::min(capacity, upper) + 1));
    ws->staged.resize(size_t(1 + pivots) * h * stride);
    if (pivots > 1) {
      ws->changed.resize(h * pivots);
      ws->touched.resize(upper);
    }
    ws->residual.resize(std::max(d, e));
    ws->energy.resize(upper + 1);
    ws->offers.reserve(2 * h);
    ws->plans.resize(h);
  }

  bool share_workspace(const RankMemory &other) {
    if (std::tie(h, d, e, stride, capacity, upper) !=
        std::tie(other.h, other.d, other.e, other.stride, other.capacity,
                 other.upper))
      return false;
    if (pivots != other.pivots)
      return false;
    ws = other.ws;
    return true;
  }
  void paired_unpack(bool on) { key.paired = value.paired = on; }
  int heads() const { return h; }
  int dim() const { return d; }
  int value_dim() const { return e; }
  size_t state_bytes() const { return bytes(storage) + bytes(counts); }
  size_t config_bytes() const {
    return bytes(priority) + bytes(metric) + bytes(quotas);
  }
  size_t workspace_bytes() const {
    return bytes(ws->changed) + bytes(ws->touched) + bytes(ws->staged) +
           bytes(ws->factors) + bytes(ws->energy) + bytes(ws->residual) +
           bytes(ws->offers) + bytes(ws->plans);
  }

  void reset() { std::fill(counts.begin(), counts.end(), 0); }
  void step(const float *q, const float *k, const float *v, const float *a,
            const float *b, float *y, int *ranks, float *damage,
            const float *decay = nullptr, const float *left = nullptr,
            const float *right = nullptr) {
    ws->offers.clear();
    int src = 0, total = 0;
    for (int i = 0; i < h; ++i) {
      auto &p = ws->plans[i];
      p = Plan{};
      int r = counts[i];
      int n = expand(src, r, q + i * d, k + i * d, v + i * e, a ? a[i] : 1.f,
                     b ? b[i] : 1.f, y + i * e, decay ? decay + i * d : nullptr,
                     left ? left + i * d : nullptr,
                     right ? right + i * d : nullptr);
      p.n = n;
      if (pivots > 1)
        stage(p, i, src);
      plan(p, i, r);
      if (pivots == 1)
        stage(p, i, src);
      src += r;
      total += n - p.drops;
    }
    if (total > capacity) {
      int need = total - capacity;
      if (need > int(ws->offers.size()))
        throw std::logic_error("no feasible allocation");
      // The total ordering also orders both offers of the same head.
      if (need < int(ws->offers.size()))
        std::nth_element(ws->offers.begin(), ws->offers.begin() + need,
                         ws->offers.end());
      for (int i = 0; i < need; ++i)
        ++ws->plans[ws->offers[i].head].drops;
      total = capacity;
    }
    commit(total);
    if (ranks || damage)
      for (int i = 0; i < h; ++i) {
        auto &p = ws->plans[i];
        if (ranks)
          ranks[i] = counts[i];
        if (damage)
          damage[i] =
              (p.drops > 0 ? p.first : 0) + (p.drops > 1 ? p.second : 0);
      }
  }

  void unpack(float *dense) {
    int index = 0;
    std::fill_n(dense, size_t(h) * d * e, 0.f);
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < counts[i]; ++j) {
        auto data = slot(index++);
        key.unpack(x(0), data);
        value.unpack(u(0), data + key.stride);
        for (int l = 0; l < d; ++l)
          add(dense + (size_t(i) * d + l) * e, u(0), x(0)[l], e);
      }
  }
};
} // namespace wigra
