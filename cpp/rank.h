#pragma once

#include "codec.h"
#include <limits>
#include <numeric>
#include <string>
#include <tuple>

extern "C" void ssyev_(const char *, const char *, const int *, float *,
                       const int *, float *, float *, const int *, int *);

extern "C" void sposv_(const char *, const int *, const int *, float *,
                       const int *, float *, const int *, int *);
namespace wigra {

struct Offer {
  float cost;
  int head, order;
  bool operator<(const Offer &o) const {
    return std::tie(cost, head, order) < std::tie(o.cost, o.head, o.order);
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
  int stride;
  bool fixed, spectral, rebase, rotate, novelty;
  float relative, anchor, friction;
  std::vector<uint8_t> storage, staged;
  std::vector<int> counts;
  std::vector<float> priority, metric;
  std::vector<int> quotas;
  std::vector<float> factors, energy, residual, gram, eigen, work;
  std::vector<Offer> offers;
  std::vector<Plan> plans;

  float *x(int i) { return factors.data() + (d + e) * i; }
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

  // Compute the excluded direction of a fixed-rank update. The
  // Householder transform moves it to the final column.
  void truncate_subspace(int head, int start, int n) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i <= j; ++i)
        gram[i + j * n] = weighted(head, x(start + i), x(start + j));
    int info = 0, length = static_cast<int>(work.size());
    if (rebase) {
      // Single-write FastRebase (arXiv:2612.28739, eqs. 27-28).
      // The orthogonal complement of the graph [I; S] is [-S^T; 1].
      // Reflecting about it spans the same subspace as a QR of the graph.
      int r = n - 1, one = 1;
      if (!r)
        return;
      float sum = 0;
      for (int j = 0; j < r; ++j)
        sum += gram[j * (n + 1)];
      float ridge = 1.e-4f * std::max(1.f, sum / r);
      for (int j = 0; j < r; ++j)
        gram[j * (n + 1)] += ridge;
      auto cross = gram.data() + r * n;
      sposv_("U", &r, &one, gram.data(), &n, cross, &n, &info);
      if (info != 0)
        throw std::runtime_error("regularized subspace solve failed");
      float inv = 1 / std::sqrt(1 + dot(cross, cross, r));
      for (int j = 0; j < r; ++j)
        gram[j] = -inv * cross[j];
      gram[r] = inv;
    } else {
      ssyev_("V", "U", &n, gram.data(), &n, eigen.data(), work.data(), &length,
             &info);
      if (info != 0)
        throw std::runtime_error("LAPACK eigensolve failed");
    }
    gram[n - 1] += std::copysign(1.f, gram[n - 1]);
    const float scale = -2.f / dot(gram.data(), gram.data(), n);
    for (int side = 0; side < 2; ++side) {
      std::fill(residual.begin(), residual.end(), 0);
      for (int i = 0; i < n; ++i)
        add(residual.data(), x(start + i) + side * d, gram[i], side ? e : d);
      for (int i = 0; i < n; ++i)
        add(x(start + i) + side * d, residual.data(), scale * gram[i],
            side ? e : d);
    }
  }

  void plan(Plan &p, int head, int r, float write_norm) {
    int n = p.n, base = 0;
    if (spectral) {
      if (n > quotas[head]) {
        truncate_subspace(head, base, n);
        p.first = weighted(head, x(n - 1), x(n - 1));
        p.drops = 1;
      }
      return;
    }
    if (n <= lower || (fixed && n <= quotas[head]))
      return;
    float total = 0;
    for (int i = 0; i < n; ++i) {
      auto a = x(base + i);
      energy[i] = weighted(head, a, a);
      total += energy[i];
    }
    if (!std::isfinite(total))
      throw std::overflow_error("nonfinite update");
    int m = 0;
    float costs[2] = {};
    if (n > r && r) {
      // Solve each symmetric 2x2 problem. Compute the small
      // eigenvalue as det/lambda_max to avoid cancellation.
      double best = std::numeric_limits<double>::infinity();
      double cosine = 1, sine = 0;
      for (int j = 0; j < r; ++j) {
        double a = energy[j], b = energy[r];
        double cross = rotate ? weighted(head, x(base + j), x(base + r)) : 0;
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
      costs[m++] = static_cast<float>(best);
      energy[p.rotate] =
          std::max(costs[0], energy[p.rotate] + energy[r] - costs[0]);
      --n;
    }
    if (n > lower) {
      p.discard = static_cast<int>(
          std::min_element(energy.begin(), energy.begin() + n) -
          energy.begin());
      costs[m++] = energy[p.discard];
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
    if (novelty && p.n > r)
      costs[0] = write_norm;
    costs[1] = std::max(costs[0], costs[1]);
    for (int i = p.drops; i < m; ++i)
      offers.push_back(
          {costs[i] * scale * (p.n - i <= r ? friction : 1.f), head, i});
  }

  // Return the number of candidate directions and the energy of the
  // unconstrained correction. All reads see the write before reduction.
  std::pair<int, float> expand(int src, int base, int r, const float *q,
                               const float *k, const float *v, float alpha,
                               float beta, float *y, const float *decay,
                               const float *left, const float *right) {
    float *w = residual.data();
    std::copy_n(v, e, w);
    std::fill_n(y, e, 0.f);
    for (int i = 0; i < r; ++i) {
      const uint8_t *data = slot(src + i);
      key.unpack(x(base + i), data);
      value.unpack(u(base + i), data + key.stride);
    }
    float kk = dot(k, k, d);
    bool writing = beta > 0 && kk > 0;
    if (writing) {
      for (int i = 0; i < r; ++i) {
        const float *axis = u(base + i);
        energy[i] = dot(axis, v, e);
        add(w, axis, -energy[i], e);
      }
      for (int i = 0; i < r; ++i) {
        const float *axis = u(base + i);
        float inc = dot(axis, w, e);
        energy[i] += inc;
        add(w, axis, -inc, e);
      }
    }
    float correction = 0;
    for (int i = 0; i < r; ++i) {
      auto a = x(base + i);
      if (decay) {
        const float projection = dot(a, right, d);
        const float write = writing ? energy[i] : 0;
        correction += write * write;
        for (int j = 0; j < d; ++j)
          a[j] = decay[j] * a[j] + projection * left[j] + write * k[j];
      } else {
        float delta = writing ? beta * (energy[i] - alpha * dot(a, k, d)) : 0;
        correction += delta * delta;
        for (int j = 0; j < d; ++j)
          a[j] = alpha * a[j] + delta * k[j];
      }
      add(y, u(base + i), dot(a, q, d), e);
    }
    if (writing) {
      float rho2 = dot(w, w, e);
      float magnitude = beta * std::sqrt(rho2);
      correction += magnitude * magnitude;
      add(y, w, beta * dot(k, q, d), e);
      if (r < e && rho2 > 1.e-12f * dot(v, v, e)) {
        auto a = x(base + r), axis = u(base + r);
        float inv = 1 / std::sqrt(rho2);
        for (int j = 0; j < d; ++j)
          a[j] = magnitude * k[j];
        for (int j = 0; j < e; ++j)
          axis[j] = inv * w[j];
        ++r;
      }
    }
    return {r, kk * correction};
  }

  void pack(uint8_t *dst, int i) {
    key.pack(dst, x(i));
    value.pack(dst + key.stride, u(i), true);
  }

  // Before allocation every incumbent can receive its updated key factor.
  // Leave its value vector packed and retain only the two possible changes:
  // one innovation or a rotated replacement. The next head reuses the scratch.
  void stage(const Plan &p, int head, int src) {
    const int r = counts[head];
    for (int j = 0; j < r; ++j) {
      key.pack(slot(src + j), x(j));
      if (spectral && p.drops)
        value.pack(slot(src + j) + key.stride, u(j), true);
    }
    if (p.n == r || (spectral && p.drops))
      return;
    if (!fixed || !p.drops)
      pack(staged.data() + head * stride, r);
    if (p.rotate < 0)
      return;
    auto incumbent = x(p.rotate), innovation = x(r);
    for (int j = 0; j < d + e; ++j)
      incumbent[j] = p.c * incumbent[j] + p.s * innovation[j];
    // Preserve the outer product while restoring unit norm.
    float mag = std::sqrt(dot(incumbent + d, incumbent + d, e));
    if (mag > 1.e-12f) {
      float inv = 1 / mag;
      for (int j = 0; j < d; ++j)
        incumbent[j] *= mag;
      for (int j = 0; j < e; ++j)
        incumbent[j + d] *= inv;
    }
    pack(staged.data() + (head + h) * stride, p.rotate);
  }

  // First compact donors to the left, then expand recipients to the right.
  // Both passes are overlap-safe even for a completely full pool.
  void commit(int total) {
    int src = 0, kept = 0;
    for (int i = 0; i < h; ++i) {
      const Plan &p = plans[i];
      int r = counts[i], size = std::min(r, p.n - p.drops);
      if (p.drops && p.rotate >= 0)
        std::memcpy(slot(src + p.rotate), staged.data() + (i + h) * stride,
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
      int n = plans[i].n - plans[i].drops;
      int r = counts[i];
      kept -= r;
      total -= n;
      if (r && total != kept)
        std::memmove(slot(total), slot(kept), size_t(r) * stride);
      if (n > r)
        std::memcpy(slot(total + r), staged.data() + i * stride, stride);
      counts[i] = n;
    }
  }

public:
  RankMemory(int heads, int dim, int vdim, int ranks, int bits,
             const std::string &policy, int floor, int cap, float power,
             std::vector<float> weights, std::vector<int> limits,
             std::vector<float> diagonal, float strength, float hold)
      : h(heads), d(dim), e(vdim), capacity(ranks), lower(floor), upper(cap),
        key(dim, bits), value(vdim, bits), stride(key.stride + value.stride),
        fixed(policy == "fixed" || policy == "spectral" || policy == "rebase"),
        spectral(policy == "spectral" || policy == "rebase"),
        rebase(policy == "rebase"), rotate(policy != "no_rotation"),
        novelty(policy == "write_energy"), relative(power), anchor(strength),
        friction(hold), priority(std::move(weights)),
        metric(std::move(diagonal)), quotas(std::move(limits)) {
    if (h <= 0 || h > 1024 || d <= 0 || d > 4096 || lower < 0 || upper < 1 ||
        upper > std::min(d, e) || lower > upper || ranks < 1 ||
        ranks < lower * h || ranks > upper * h ||
        (static_cast<int64_t>(ranks) + h) * (d + e) > 200000000)
      throw std::invalid_argument("invalid dimensions or rank limits");
    if (!fixed && !novelty && rotate && policy != "wigra")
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
    factors.resize((d + e) * (std::min(capacity, upper) + 1));
    staged.resize(size_t(2) * h * stride);
    residual.resize(std::max(d, e));
    energy.resize(upper + 1);
    offers.reserve(2 * h);
    plans.resize(h);
    if (spectral) {
      int n = *std::max_element(quotas.begin(), quotas.end()) + 1;
      gram.resize(n * n);
      if (!rebase) {
        eigen.resize(n);
        work.resize(34 * n);
      }
    }
  }

  void reserve_offers() { offers.reserve(2 * h); }
  int heads() const { return h; }
  int dim() const { return d; }
  int value_dim() const { return e; }
  size_t state_bytes() const { return bytes(storage) + bytes(counts); }
  size_t config_bytes() const {
    return bytes(priority) + bytes(metric) + bytes(quotas);
  }
  size_t workspace_bytes() const {
    return bytes(staged) + bytes(factors) + bytes(energy) + bytes(residual) +
           bytes(offers) + bytes(plans) + bytes(gram) + bytes(eigen) +
           bytes(work);
  }

  void reset() { std::fill(counts.begin(), counts.end(), 0); }
  void step(const float *q, const float *k, const float *v, const float *a,
            const float *b, float *y, int *ranks, float *damage,
            const float *decay = nullptr, const float *left = nullptr,
            const float *right = nullptr) {
    offers.clear();
    int src = 0, total = 0;
    for (int i = 0; i < h; ++i) {
      auto &p = plans[i];
      p = Plan{};
      int r = counts[i];
      auto [n, norm] = expand(
          src, 0, r, q + i * d, k + i * d, v + i * e, a ? a[i] : 1.f,
          b ? b[i] : 1.f, y + i * e, decay ? decay + i * d : nullptr,
          left ? left + i * d : nullptr, right ? right + i * d : nullptr);
      p.n = n;
      plan(p, i, r, norm);
      stage(p, i, src);
      src += r;
      total += n - p.drops;
    }
    if (total > capacity) {
      int need = total - capacity;
      if (need > int(offers.size()))
        throw std::logic_error("no feasible allocation");
      // The total ordering also orders both offers of the same head.
      if (need < int(offers.size()))
        std::nth_element(offers.begin(), offers.begin() + need, offers.end());
      for (int i = 0; i < need; ++i)
        ++plans[offers[i].head].drops;
      total = capacity;
    }
    commit(total);
    if (ranks || damage)
      for (int i = 0; i < h; ++i) {
        auto &p = plans[i];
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
