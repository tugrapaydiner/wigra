#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dense.h>
#include <memory>
#include <numeric>
#include <tuple>
#include <vector>

namespace wigra {
namespace ritz {
constexpr int D = 64, E = 63;
using Vec = std::array<double, D>;
using Mat = std::array<Vec, D>;

inline double inner(const Vec &a, const Vec &b, int n) {
  double p[4]{};
  int i = 0;
  for (; i + 3 < n; i += 4)
    for (int j = 0; j < 4; ++j)
      p[j] += a[i + j] * b[i + j];
  double sum = (p[0] + p[1]) + (p[2] + p[3]);
  for (; i < n; ++i)
    sum += a[i] * b[i];
  return sum;
}
inline double normalize(Vec &x, int n) {
  double u = std::sqrt(inner(x, x, n));
  if (!(u > 0 && std::isfinite(u)))
    throw std::overflow_error("singular trial direction");
  double factor = 1. / u;
  for (int j = 0; j < n; ++j)
    x[j] *= factor;
  return u;
}

struct Decision {
  int start = 0, n = 0, drops = 0;
  bool alternate = false;
  double first = 0, second = 0;
};

struct Trial : Decision {
  double trace = 0, ridge = 0;
  Vec a, b;
};

// Cholesky in double precision. The rows of inv contain the columns of
// the inverse lower triangle, so their squared norms give diag((G+tI)^-1).
struct Search {
  Mat gram, lower, inv;

  void refine(Vec &x, int n) const {
    // Apply (G + ridge I)^-1 without forming the inverse.
    // The diagonal of lower contains reciprocal pivots.
    for (int i = 0; i < n; ++i)
      x[i] = (x[i] - inner(lower[i], x, i)) * lower[i][i];
    for (int i = n - 1; i >= 0; --i) {
      double a = x[i];
      for (int j = i + 1; j < n; ++j)
        a -= lower[j][i] * x[j];
      x[i] = a * lower[i][i];
    }
  }
  static void orthogonalize(Trial &t, int n) {
    normalize(t.a, n);
    for (int pass = 0; pass < 2; ++pass) {
      double a = inner(t.a, t.b, n);
      for (int i = 0; i < n; ++i)
        t.b[i] -= a * t.a[i];
    }
    normalize(t.b, n);
  }
  // inv[i] is column i of L^-1, which is zero above its diagonal.
  double entry(int i, int j, int n) const {
    double s = 0;
    for (int k = std::max(i, j); k < n; ++k)
      s += inv[i][k] * inv[j][k];
    return s;
  }
  void pivot(Trial &t, int n, int p, double peak) const {
    // Take column p of B and maximize the remaining Schur diagonal.
    int q = -1;
    double high = -1;
    for (int i = 0; i < n; ++i) {
      t.a[i] = entry(i, p, n);
      if (i == p)
        continue;
      double a = t.b[i] - t.a[i] * t.a[i] / peak;
      if (a > high) {
        q = i;
        high = a;
      }
    }
    if (q < 0 || !(high > 0))
      throw std::overflow_error("singular inverse pivot");
    for (int i = 0; i < n; ++i)
      t.b[i] = entry(i, q, n);
  }
  void single(Trial &t, int n, uint8_t *bytes) {
    // The graph direction is parallel to the final row of L^-1.
    // Its shifted quotient is the reciprocal squared row norm.
    Vec &v = lower[0];
    for (int i = 0; i < n; ++i)
      v[i] = inv[i][n - 1];
    double sq = inner(v, v, n);
    double cost = std::max(0., 1. / sq - t.ridge);
    if (cost >= t.first)
      return;
    double scale = 1. / std::sqrt(sq);
    for (int i = 0; i < n; ++i)
      v[i] *= scale;
    std::memcpy(bytes, v.data(), n * sizeof(double));
    t.alternate = true;
    t.second += t.first - cost;
    t.first = cost;
  }
  void solve(const float *x, int step, int n, const float *root, Trial &t,
             bool graph = false, bool iterate = false,
             uint8_t *spare = nullptr) {
    if (n < 1 || n > D)
      throw std::logic_error("invalid active dimension");
    double sum = 0;
    for (int i = 0; i < n; ++i) {
      auto &y = lower[i];
      for (int k = 0; k < D; ++k)
        y[k] = double(x[step * i + k]) * root[k];
      for (int j = 0; j <= i; ++j)
        gram[i][j] = gram[j][i] = inner(y, lower[j], D);
      if (i + 1 < n)
        sum += gram[i][i];
    }
    t.ridge = 1.e-4 * std::max(1., sum / std::max(1, n - 1));
    t.trace = 0;
    if (n == 1) {
      t.first = gram[0][0];
      t.a[0] = 1.;
      t.trace = 1. / (t.ridge + t.first);
      return;
    }
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < i; ++j)
        lower[i][j] = (gram[i][j] - inner(lower[i], lower[j], j)) * lower[j][j];
      double p = gram[i][i] + t.ridge - inner(lower[i], lower[i], i);
      if (!(p > 0 && std::isfinite(p)))
        throw std::overflow_error("invalid ridge factor");
      lower[i][i] = 1. / std::sqrt(p);
    }
    if (graph) {
      // The final inverse column is proportional to the solution
      // of L^T u = e_last. This control uses a fixed quota.
      t.a[n - 1] = 1.;
      for (int i = n - 2; i >= 0; --i) {
        double a = 0;
        for (int k = i + 1; k < n; ++k)
          a += t.a[k] * lower[k][i];
        t.a[i] = -a * lower[i][i];
      }
      normalize(t.a, n);
      if (iterate) {
        for (int pass = 0; pass < 2; ++pass) {
          refine(t.a, n);
          normalize(t.a, n);
        }
      }
      t.first = 0.;
      for (int i = 0; i < n; ++i)
        t.first += t.a[i] * inner(gram[i], t.a, n);
      t.first = std::max(0., t.first);
      return;
    }
    int other = 0;
    double peak = 0.;
    for (int j = 0; j < n; ++j) {
      auto &u = inv[j];
      std::fill_n(u.data(), j, 0.);
      u[j] = lower[j][j];
      for (int i = j + 1; i < n; ++i) {
        double a = 0;
        for (int l = j; l < i; ++l)
          a += lower[i][l] * u[l];
        u[i] = -a * lower[i][i];
      }
      double h = spare ? entry(j, j, n) : inner(u, u, n);
      if (spare)
        t.b[j] = h;
      t.trace += h;
      if ((spare || j < n - 1) && h > peak) {
        other = j;
        peak = h;
      }
    }
    if (spare)
      pivot(t, n, other, peak);
    else {
      // One ray reproduces the single-write graph. The second tests a
      // resident coordinate chosen without seeing any subsequent read.
      for (int i = 0; i < n; ++i) {
        t.a[i] = inv[i][n - 1] * inv[n - 1][n - 1];
        t.b[i] = inner(inv[i], inv[other], n);
      }
    }
    orthogonalize(t, n);
    if (iterate) {
      for (int pass = 0; pass < 2; ++pass) {
        refine(t.a, n);
        refine(t.b, n);
        orthogonalize(t, n);
      }
    }
    double aa = 0, ab = 0, bb = 0;
    for (int i = 0; i < n; ++i) {
      auto u = inner(gram[i], t.a, n), v = inner(gram[i], t.b, n);
      aa += u * t.a[i];
      ab += v * t.a[i];
      bb += v * t.b[i];
    }
    double gap = std::hypot(aa - bb, 2. * ab);
    double c = 1., s = 0.;
    if (gap > 0) {
      c = aa >= bb ? aa - bb + gap : 2 * ab;
      s = aa >= bb ? 2 * ab : bb - aa + gap;
      double scale = 1. / std::hypot(c, s);
      c *= scale;
      s *= scale;
    }
    t.first = std::max(0., (aa + bb - gap) * .5);
    t.second = std::max(t.first, (aa + bb + gap) * .5);
    for (int i = 0; i < n; ++i) {
      double a = t.a[i], b = t.b[i];
      t.a[i] = c * b - s * a;
      t.b[i] = c * a + s * b;
    }
    if (!std::isfinite(aa + bb + gap))
      throw std::overflow_error("invalid projected loss");
    if (spare)
      single(t, n, spare);
  }
};
struct Move {
  double cost;
  int head, order;
  bool operator<(const Move &o) const {
    return std::tie(cost, head, order) < std::tie(o.cost, o.head, o.order);
  }
};
struct Workspace {
  Search search;
  Trial trial;
  std::vector<float> factors, x, y;
  std::vector<Decision> plan;
  std::vector<Move> offers;
  std::array<float, D> temp;
  std::array<float, D + E> extra;
  Workspace(int h, int a, int w, int slots)
      : factors((slots + h) * (D + w)), x(h * a), y(h * a), plan(h) {
    offers.reserve(2 * h);
  }
  size_t size() const {
    return sizeof(search) + sizeof(trial) + sizeof(temp) + sizeof(extra) +
           bytes(factors) + bytes(x) + bytes(y) + bytes(plan) + bytes(offers);
  }
};

class Memory {
  static int valid(int rank, int max) {
    if (rank < 1 || rank > max)
      throw std::invalid_argument("invalid dimension");
    return rank;
  }
  int h, c, w, slots, floor;
  bool fixed, energy, graph, pivoted;
  float anchor;
  Codec key, value;
  MatrixMemory core;
  std::shared_ptr<Workspace> ws;
  std::vector<_Float16> vectors;
  std::vector<float> scale, root, priority;
  std::vector<int> quotas, counts;
  int64_t allowance;
  std::vector<int> work;

  bool refine_layer() const {
    if (!allowance || graph)
      return allowance > 0;
    int64_t total = 0;
    for (int count : counts)
      total += work[count];
    return total <= allowance;
  }
  std::vector<uint8_t> packed;

  void rotate(int head, float *v, bool inverse) const {
    for (int i = 0; i < c; ++i) {
      int j = head * c + (inverse ? c - 1 - i : i);
      auto a = vectors.data() + j * E;
      float *work = ws->temp.data();
      for (int z = 0; z < E; ++z)
        work[z] = a[z];
      float factor = scale[j] * dot(work, v, E);
      add(v, work, factor, E);
    }
  }
  float *slot(int i) const { return ws->factors.data() + i * (D + w); }
  uint8_t *row(int i) {
    return packed.data() + i * (key.stride + value.stride);
  }

  // Two modified Gram-Schmidt passes in the stored value frame. Current
  // reads use all directions, including an innovation that might be rejected.
  float expand(Trial &t, int src, int r, const float *q, const float *k,
               const float *v, float *y, const float *decay, const float *left,
               const float *right) {
    auto tmp = ws->temp.data();
    auto residual = ws->extra.data();
    std::copy_n(v, w, residual);

    t.n = r;
    t.drops = 0;
    t.alternate = false;
    t.first = t.second = 0;
    float k2 = dot(k, k, D);
    for (int j = 0; j < r; ++j) {
      auto x = slot(t.start + j);
      auto u = x + D;
      auto data = row(src + j);
      key.unpack(x, data);
      value.unpack(u, data + key.stride);
      tmp[j] = dot(u, v, w);
      add(residual, u, -tmp[j], w);
    }
    for (int j = 0; j < r; ++j) {
      auto u = slot(t.start + j) + D;
      float p = dot(u, residual, w);
      tmp[j] += p;
      add(residual, u, -p, w);
    }
    float v2 = dot(v, v, w);
    std::fill_n(y, w, 0.f);
    float total = 0;
    for (int j = 0; j < r; ++j) {
      float *x = slot(t.start + j);
      float p = dot(right, x, D);
      total += tmp[j] * tmp[j];
      for (int l = 0; l < D; ++l)
        x[l] = decay[l] * x[l] + left[l] * p + k[l] * tmp[j];
      add(y, x + D, dot(x, q, D), w);
    }
    float sq = dot(residual, residual, w);
    add(y, residual, dot(k, q, D), w);
    if (k2 > 0 && r < w && sq > 1.e-12f * v2) {
      auto x = slot(t.start + r);
      float m = std::sqrt(sq), inv = 1 / m;
      for (int l = 0; l < D; ++l)
        x[l] = m * k[l];
      for (int l = 0; l < w; ++l)
        x[D + l] = inv * residual[l];
      ++t.n;
    }
    return (total + sq) * k2;
  }
  void plan(int i, int r, Trial &t, float write, bool iterate, int src) {
    if (t.n <= floor || (fixed && t.n <= quotas[i]))
      return;
    // The old rows of this head are dead. Each expanded rank n >= 2
    // releases at least 73(n-1) bytes, enough for three n-vectors.
    const size_t size = t.n * sizeof(double);
    if (size_t(r * (key.stride + value.stride)) < 3 * size)
      throw std::logic_error("insufficient column storage");
    auto data = row(src);
    ws->search.solve(slot(t.start), D + w, t.n, root.data() + D * i, t, graph,
                     iterate, pivoted ? data + 2 * size : nullptr);
    std::memcpy(data, t.a.data(), size);
    if (!fixed && t.n > r && r > floor)
      std::memcpy(data + size, t.b.data(), size);
    if (fixed) {
      t.drops = t.n - quotas[i];
      return;
    }
    double multiplier = priority[i];
    if (anchor > 0) {
      double q = (quotas[i] + .5) / (r + .5);
      multiplier *= anchor == 3 ? q * q * q : std::pow(q, anchor);
    }
    double a = energy && t.n > r ? write : t.first;
    if (!std::isfinite(multiplier * (a + t.second)))
      throw std::overflow_error("nonfinite removal cost");
    ws->offers.push_back({a * multiplier, i, 0});
    if (t.n > r && r > floor)
      ws->offers.push_back({std::max(a, t.second) * multiplier, i, 1});
  }
  void cut(const Decision &t, Vec &u, int n, Vec *next) {
    u[n - 1] += std::copysign(1., u[n - 1]);
    double scale = -2. / inner(u, u, n);
    auto z = ws->extra.data();
    std::fill_n(z, D + w, 0.f);
    for (int i = 0; i < n; ++i)
      add(z, slot(t.start + i), float(u[i]), D + w);
    for (int i = 0; i < n - 1; ++i)
      add(slot(t.start + i), z, float(scale * u[i]), D + w);
    if (next) {
      double gain = scale * inner(u, *next, n);
      for (int i = 0; i < n - 1; ++i)
        (*next)[i] += gain * u[i];
    }
  }
  void commit(int *ranks, float *loss) {
    // Finish the cuts before packing. A head gaining a slot can
    // overwrite another head's pending directions in the old layout.
    int src = 0;
    auto &a = ws->trial.a;
    auto &b = ws->trial.b;
    for (int i = 0; i < h; ++i) {
      const auto &t = ws->plan[i];
      if (t.drops) {
        auto data = row(src);
        const size_t size = t.n * sizeof(double);
        bool single = t.drops == 1 && t.alternate;
        std::memcpy(a.data(), single ? data + 2 * size : data, size);
        if (t.drops == 2)
          std::memcpy(b.data(), data + size, size);
        cut(t, a, t.n, t.drops == 2 ? &b : nullptr);
        if (t.drops == 2)
          cut(t, b, t.n - 1, nullptr);
      }
      src += counts[i];
    }
    int start = 0;
    for (int i = 0; i < h; ++i) {
      const auto &t = ws->plan[i];
      int k = t.n - t.drops;
      counts[i] = k;
      if (ranks)
        ranks[i] = c + k;
      if (loss)
        loss[i] = float(t.drops == 0   ? 0
                        : t.drops == 1 ? t.first
                                       : t.first + t.second);
      if (k < 0 || start + k > slots)
        throw std::logic_error("invalid rank allocation");
      for (int j = 0; j < k; ++j) {
        auto x = slot(t.start + j);
        auto data = row(start + j);
        key.pack(data, x);
        value.pack(data + key.stride, x + D, true);
      }
      start += k;
    }
  }

public:
  Memory(int heads, int rank, int capacity, int minimum, bool hold,
         bool unweighted, float strength, std::vector<int> limits,
         std::vector<float> weights, std::vector<float> metric,
         std::vector<float> frame, bool ridge, int64_t budget = 0,
         std::vector<int> charges = {}, bool pair_pivot = false)
      : h(valid(heads, 128)), c(valid(rank, E - 1)), w(E - c), slots(capacity),
        floor(minimum), fixed(hold), energy(unweighted), graph(ridge),
        pivoted(pair_pivot), anchor(strength), key(D, 8), value(E - rank, 8),
        core(heads, D, rank, D, 8, "gated"), root(std::move(metric)),
        priority(std::move(weights)), quotas(std::move(limits)),
        allowance(budget), work(std::move(charges)) {
    if (allowance < 0 ||
        int(work.size()) != ((allowance > 0 && !graph) ? w + 1 : 0) ||
        std::any_of(work.begin(), work.end(), [](int x) { return x <= 0; }))
      throw std::invalid_argument("invalid iteration charges");
    if ((fixed && energy) || (graph && !fixed) || (pivoted && graph))
      throw std::invalid_argument("invalid estimator policy");
    if (h < 1 || h > 128 || c < 1 || c >= E || floor < 1 || floor > w ||
        floor * h > slots || slots > w * h || int(quotas.size()) != h ||
        int(priority.size()) != h || int(root.size()) != h * D ||
        int(frame.size()) != h * c * E || !(anchor >= 0 && anchor <= 8))
      throw std::invalid_argument("invalid pool or configuration");
    for (int r : quotas)
      if (r < floor || r > w)
        throw std::invalid_argument("invalid quota");
    if (std::accumulate(quotas.begin(), quotas.end(), 0) != slots)
      throw std::invalid_argument("quota total mismatch");
    for (float x : priority)
      if (!(x > 0 && std::isfinite(x)))
        throw std::invalid_argument("invalid head price");
    for (float &x : root) {
      if (!(x > 0 && std::isfinite(x)))
        throw std::invalid_argument("invalid read metric");
      x = std::sqrt(x);
    }
    ws = std::make_shared<Workspace>(h, c, w, slots);
    packed.resize(slots * (key.stride + value.stride));
    counts.resize(h);
    vectors.resize(h * c * E);
    scale.resize(h * c);
    for (int i = 0; i < h * c; ++i) {
      auto x = ws->temp.data();
      for (int j = 0; j < E; ++j) {
        int a = i * E + j;
        vectors[a] = static_cast<_Float16>(frame[a]);
        x[j] = vectors[a];
        if (!std::isfinite(x[j]))
          throw std::invalid_argument("nonfinite reflector");
      }
      float norm = dot(x, x, E);
      scale[i] = norm > 0 ? -2.f / norm : 0;
    }
  }
  int heads() const { return h; }
  int dim() const { return D; }
  int value_dim() const { return E; }
  bool uses_gate() const { return false; }
  size_t state_bytes() const {
    return core.state_bytes() + bytes(packed) + bytes(counts);
  }
  size_t config_bytes() const {
    return bytes(vectors) + bytes(scale) + bytes(root) + bytes(priority) +
           bytes(quotas) + sizeof(anchor) + bytes(work) +
           (allowance ? sizeof(allowance) : 0);
  }
  size_t workspace_bytes() const { return core.workspace_bytes() + ws->size(); }
  bool share_workspace(const Memory &other) {
    if (std::tie(h, c, slots) != std::tie(other.h, other.c, other.slots))
      return false;
    if (!core.share_workspace(other.core))
      return false;
    ws = other.ws;
    return true;
  }
  void reset() {
    core.reset();
    std::fill(counts.begin(), counts.end(), 0);
  }
  void step(const float *q, const float *k, const float *v, const float *,
            const float *, float *y, int *ranks, float *loss,
            const float *decay, const float *left, const float *right) {
    for (int i = 0; i < h; ++i) {
      auto out = y + E * i;
      std::copy_n(v + E * i, E, out);
      rotate(i, out, false);
      std::copy_n(out, c, ws->x.data() + c * i);
    }
    core.step(q, k, ws->x.data(), nullptr, nullptr, ws->y.data(), nullptr,
              nullptr, decay, left, right);
    ws->offers.clear();
    bool iterate = refine_layer();
    int src = 0, bank = 0, charge = 0;
    for (int i = 0; i < h; ++i) {
      auto &t = ws->trial;
      t.start = bank;
      int a = D * i, r = counts[i];
      auto out = y + E * i;
      // expand copies the residual input before writing to y.
      float price = expand(t, src, r, q + a, k + a, out + c, out + c, decay + a,
                           left + a, right + a);
      plan(i, r, t, price, iterate, src);
      ws->plan[i] = t;
      std::copy_n(ws->y.data() + c * i, c, out);
      rotate(i, out, true);
      charge += std::max(t.n - t.drops, floor);
      src += r;
      bank += t.n;
    }
    if (charge > slots) {
      int need = charge - slots;
      auto &offers = ws->offers;
      if (need > int(offers.size()))
        throw std::logic_error("infeasible allocation");
      if (need < int(offers.size()))
        std::nth_element(offers.begin(), offers.begin() + need, offers.end());
      for (int i = 0; i < need; ++i)
        ++ws->plan[offers[i].head].drops;
    }
    commit(ranks, loss);
  }
};
} // namespace ritz
} // namespace wigra
