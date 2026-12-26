#pragma once
#include <memory>

#include "codec.h"
#include "matching.h"
#include "packet.h"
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
  int head;
  uint8_t order;
  bool deferred;
  bool operator<(const Offer &o) const {
    return std::tie(deferred, cost, head, order) <
           std::tie(o.deferred, o.cost, o.head, o.order);
  }
};

struct Uniform {
  float operator()(int) const { return 1.f; }
};

struct Plan {
  int n = 0, drops = 0, rotate = -1, discard = -1;
  float c = 1, s = 0, first = 0, second = 0;
};

// One batch element, attention layer and recurrent pool. State is packed
// contiguously by head. Candidate factors live only in the token workspace.
class RankMemory {
  friend class SubspaceMemory;
  int h, d, e, capacity, lower, upper;
  Codec key, value;
  int stride, pivots;
  bool fixed, spectral, rebase, rotate, novelty;
  float relative, anchor, friction;
  std::vector<uint8_t> storage;
  std::vector<int> counts;
  std::vector<float> priority, metric;
  std::vector<int> quotas;

  struct Workspace {
    std::vector<uint8_t> staged, touched;
    std::vector<int> changed;
    std::vector<float> factors, energy, residual, gram, eigen, work;
    std::vector<Offer> offers;
    std::vector<Plan> plans;
    std::unique_ptr<PacketPrices> packets;
    std::unique_ptr<Matching> matching;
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

  // Compute the excluded direction of a fixed-rank update. The
  // Householder transform moves it to the final column.
  void truncate_subspace(int head, int start, int n) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i <= j; ++i)
        ws->gram[i + j * n] = weighted(head, x(start + i), x(start + j));
    int info = 0, length = static_cast<int>(ws->work.size());
    if (rebase) {
      // Single-write FastRebase (arXiv:2612.28739, eqs. 27-28).
      // The orthogonal complement of the graph [I; S] is [-S^T; 1].
      // Reflecting about it spans the same subspace as a QR of the graph.
      int r = n - 1, one = 1;
      if (!r)
        return;
      float sum = 0;
      for (int j = 0; j < r; ++j)
        sum += ws->gram[j * (n + 1)];
      float ridge = 1.e-4f * std::max(1.f, sum / r);
      for (int j = 0; j < r; ++j)
        ws->gram[j * (n + 1)] += ridge;
      auto cross = ws->gram.data() + r * n;
      sposv_("U", &r, &one, ws->gram.data(), &n, cross, &n, &info);
      if (info != 0)
        throw std::runtime_error("regularized subspace solve failed");
      float inv = 1 / std::sqrt(1 + dot(cross, cross, r));
      for (int j = 0; j < r; ++j)
        ws->gram[j] = -inv * cross[j];
      ws->gram[r] = inv;
    } else {
      ssyev_("V", "U", &n, ws->gram.data(), &n, ws->eigen.data(),
             ws->work.data(), &length, &info);
      if (info != 0)
        throw std::runtime_error("LAPACK eigensolve failed");
    }
    ws->gram[n - 1] += std::copysign(1.f, ws->gram[n - 1]);
    const float scale = -2.f / dot(ws->gram.data(), ws->gram.data(), n);
    for (int side = 0; side < 2; ++side) {
      std::fill(ws->residual.begin(), ws->residual.end(), 0);
      for (int i = 0; i < n; ++i)
        add(ws->residual.data(), x(start + i) + side * d, ws->gram[i],
            side ? e : d);
      for (int i = 0; i < n; ++i)
        add(x(start + i) + side * d, ws->residual.data(), scale * ws->gram[i],
            side ? e : d);
    }
  }

  float pivot(Plan &p, int head, int r) {
    // Solve each symmetric 2x2 problem. Compute the small
    // eigenvalue as det/lambda_max to avoid cancellation.
    double best = std::numeric_limits<double>::infinity();
    double cosine = 1, sine = 0;
    for (int j = 0; j < r; ++j) {
      double a = ws->energy[j], b = ws->energy[r];
      double cross = rotate ? weighted(head, x(j), x(r)) : 0;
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

  void plan(Plan &p, int head, int r, float write_norm, float forecast) {
    int n = p.n, base = 0;
    if (spectral) {
      if (n > quotas[head]) {
        truncate_subspace(head, base, n);
        p.first = weighted(head, x(n - 1), x(n - 1));
        p.drops = 1;
      }
      return;
    }
    // Protect every established floor slot. If too many cold heads
    // activate at once, defer only the admissions that cannot fit.
    const int minimum = std::min(lower, r);
    if (n <= minimum || (fixed && n <= quotas[head]))
      return;
    float total = 0;
    for (int i = 0; i < n; ++i) {
      auto a = x(base + i);
      ws->energy[i] = weighted(head, a, a);
      total += ws->energy[i];
    }
    if (!std::isfinite(total))
      throw std::overflow_error("nonfinite update");
    int m = 0;
    float costs[2] = {};
    if (ws->matching) {
      m = !fixed && n > r && n > minimum + 1 ? 2 : 1;
      auto inner = [&](int i, int j) { return weighted(head, x(i), x(j)); };
      auto encode = [&](int row, int i, int j, float c, float s) {
        auto factor = ws->work.data();
        for (int k = 0; k < d + e; ++k)
          factor[k] = c * x(i)[k] + s * x(j)[k];
        normalize(factor);
        auto data = ws->staged.data() + (head + row * h) * stride;
        key.pack(data, factor);
        value.pack(data + key.stride, factor + d, true);
      };
      ws->matching->plan(head, n, n > r, m == 2, ws->energy.data(), costs,
                         inner, encode);
    } else {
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
    }
    p.first = costs[0];
    p.second = costs[1];
    if (fixed) {
      p.drops = p.n - quotas[head];
      return;
    }
    float scale = priority[head] * forecast;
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
    if (ws->packets) {
      ws->packets->set_scale(head, scale);
      return;
    }
    if (novelty && p.n > r)
      costs[0] = write_norm;
    costs[1] = std::max(costs[0], costs[1]);
    for (int i = p.drops; i < m; ++i)
      ws->offers.push_back({costs[i] * scale * (p.n - i <= r ? friction : 1.f),
                            head, static_cast<uint8_t>(i), p.n <= lower});
  }

  // Return the number of candidate directions and the energy of the
  // unconstrained correction. All reads see the write before reduction.
  std::pair<int, float> expand(int src, int base, int r, const float *q,
                               const float *k, const float *v, float alpha,
                               float beta, float *y, const float *decay,
                               const float *left, const float *right) {
    float *w = ws->residual.data();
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
        ws->energy[i] = dot(axis, v, e);
        add(w, axis, -ws->energy[i], e);
      }
      for (int i = 0; i < r; ++i) {
        const float *axis = u(base + i);
        float inc = dot(axis, w, e);
        ws->energy[i] += inc;
        add(w, axis, -inc, e);
      }
    }
    float correction = 0;
    for (int i = 0; i < r; ++i) {
      auto a = x(base + i);
      if (decay) {
        const float projection = dot(a, right, d);
        const float write = writing ? ws->energy[i] : 0;
        correction += write * write;
        for (int j = 0; j < d; ++j)
          a[j] = decay[j] * a[j] + projection * left[j] + write * k[j];
      } else {
        float delta =
            writing ? beta * (ws->energy[i] - alpha * dot(a, k, d)) : 0;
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
  // The basic policy leaves value vectors packed and stages the innovation
  // and one rotated replacement. Multiple rotations and joint cuts stage
  // their own replacements during planning.
  void stage(const Plan &p, int head, int src) {
    const int r = counts[head];
    for (int j = 0; j < r; ++j) {
      key.pack(slot(src + j), x(j));
      if (spectral && p.drops)
        value.pack(slot(src + j) + key.stride, u(j), true);
    }
    if (p.n == r || (spectral && p.drops))
      return;
    if (!fixed || !p.drops || ws->matching)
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
      if (ws->matching && p.drops) {
        size = ws->matching->apply(i, p.drops, r, slot(src), ws->staged.data(),
                                   h, stride);
      } else if (pivots > 1 && p.drops && r && p.n > r) {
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
      if (!ws->matching && size < r) {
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
        pivots(steps), fixed(policy == "fixed" || policy == "fixed_matching" ||
                             policy == "spectral" || policy == "rebase"),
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
    if (pivots < 1 || pivots > 16 ||
        (pivots > 1 && policy != "wigra" && policy != "fixed"))
      throw std::invalid_argument(
          "multiple pivots require wigra or fixed and at most 16 steps");
    if (policy == "packet") {
      if (power != 0 || hold != 1)
        throw std::invalid_argument(
            "packet allocation requires absolute loss and unit friction");
      ws->packets = std::make_unique<PacketPrices>(h, d, e);
    } else if (policy == "matching" || policy == "fixed_matching" ||
               policy == "star") {
      ws->matching = std::make_unique<Matching>(h, std::min(capacity, upper),
                                                policy != "star");
      ws->work.resize(d + e);
    } else if (!fixed && !novelty && rotate && policy != "wigra")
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
    ws->staged.resize(size_t(ws->matching ? 4 : 1 + pivots) * h * stride);
    if (pivots > 1) {
      ws->changed.resize(h * pivots);
      ws->touched.resize(upper);
    }
    ws->residual.resize(std::max(d, e));
    ws->energy.resize(upper + 1);
    reserve_offers();
    ws->plans.resize(h);
    if (spectral) {
      int n = *std::max_element(quotas.begin(), quotas.end()) + 1;
      ws->gram.resize(n * n);
      if (!rebase) {
        ws->eigen.resize(n);
        ws->work.resize(34 * n);
      }
    }
  }

  void reserve_offers() {
    if (!ws->packets)
      ws->offers.reserve(2 * h);
  }
  bool share_workspace(const RankMemory &other) {
    if (std::tie(h, d, e, stride, capacity, upper) !=
        std::tie(other.h, other.d, other.e, other.stride, other.capacity,
                 other.upper))
      return false;
    if (pivots != other.pivots ||
        bool(ws->matching) != bool(other.ws->matching) ||
        (ws->matching &&
         ws->matching->residents != other.ws->matching->residents) ||
        bool(ws->packets) != bool(other.ws->packets) ||
        ws->gram.size() != other.ws->gram.size() ||
        ws->work.size() != other.ws->work.size() ||
        ws->eigen.size() != other.ws->eigen.size())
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
           bytes(ws->offers) + bytes(ws->plans) + bytes(ws->gram) +
           bytes(ws->eigen) + bytes(ws->work) +
           (ws->packets ? ws->packets->bytes_used() : 0) +
           (ws->matching ? ws->matching->bytes_used() : 0);
  }

  void reset() { std::fill(counts.begin(), counts.end(), 0); }
  template <typename Forecast = Uniform>
  void step(const float *q, const float *k, const float *v, const float *a,
            const float *b, float *y, int *ranks, float *damage,
            const float *decay = nullptr, const float *left = nullptr,
            const float *right = nullptr,
            const Forecast &forecast = Uniform{}) {
    ws->offers.clear();
    int src = 0, total = 0;
    for (int i = 0; i < h; ++i) {
      auto &p = ws->plans[i];
      p = Plan{};
      int r = counts[i];
      auto [n, norm] = expand(
          src, 0, r, q + i * d, k + i * d, v + i * e, a ? a[i] : 1.f,
          b ? b[i] : 1.f, y + i * e, decay ? decay + i * d : nullptr,
          left ? left + i * d : nullptr, right ? right + i * d : nullptr);
      p.n = n;
      if (pivots > 1)
        stage(p, i, src);
      plan(p, i, r, norm, forecast(i));
      if (ws->packets) {
        auto &prices = *ws->packets;
        if (p.rotate >= 0)
          std::copy_n(x(p.rotate), d + e, prices.save());
        stage(p, i, src);
        if (p.rotate >= 0)
          std::copy_n(prices.save(), d + e, x(p.rotate));
        const uint8_t *offer = ws->staged.data() + i * stride;
        prices.price(p, i, r, lower, key, value, slot(src), offer,
                     offer + h * stride, ws->factors.data(),
                     metric.empty() ? nullptr : metric.data() + i * d,
                     k + i * d, ws->residual.data(), b ? b[i] : 1.f);
      } else if (pivots == 1) {
        stage(p, i, src);
      }
      src += r;
      total += n - p.drops;
    }
    if (total > capacity && ws->packets) {
      ws->packets->solve(ws->plans, total - capacity);
      total = capacity;
    } else if (total > capacity) {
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
