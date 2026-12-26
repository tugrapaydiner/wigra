#pragma once
#include "codec.h"
#include <array>
#include <limits>
#include <tuple>

namespace wigra {

// Differences between the actual packed candidates. A common matrix
// residual cancels, so its dense expansion is never required.
class PacketPrices {
  int h, d, e;
  struct Menu {
    std::array<double, 3> cost;
    double scale;
    int maximum;
    bool deferred;
  };
  struct Atom {
    float *key, *value, *weighted;
    double cross;
  };
  std::vector<Menu> menus;
  std::vector<float> terms;
  struct Removal {
    double cost;
    int head, order;
    bool operator<(const Removal &b) const {
      return std::tie(cost, head, order) < std::tie(b.cost, b.head, b.order);
    }
  };
  struct Pair {
    double both, first;
    int head;
    bool operator<(const Pair &b) const {
      return std::tie(both, head) < std::tie(b.both, b.head);
    }
  };
  std::vector<Removal> singles;
  std::vector<Pair> pairs;
  std::vector<double> prefix;
  std::vector<int> cheapest;

  double product(const Atom &a, const Atom &b) const {
    return double(dot(a.weighted, b.key, d)) * dot(a.value, b.value, e);
  }

public:
  PacketPrices(int heads, int keys, int values)
      : h(heads), d(keys), e(values), menus(h), terms(4 * (2 * d + e) + d + e),
        prefix(h + 1), cheapest(h) {
    singles.reserve(2 * h);
    pairs.reserve(h);
  }
  size_t bytes_used() const {
    return bytes(menus) + bytes(terms) + bytes(prefix) + bytes(cheapest) +
           bytes(singles) + bytes(pairs);
  }
  void set_scale(int head, float scale) { menus[head].scale = scale; }
  float *save() { return terms.data() + 4 * (2 * d + e); }

  template <class Plan>
  void price(Plan &p, int head, int r, int floor, const Codec &key,
             const Codec &value, const uint8_t *incumbents,
             const uint8_t *grown, const uint8_t *rotated, float *factors,
             const float *weights, const float *k, const float *residual,
             float beta) {
    auto &menu = menus[head];
    const int stride = key.stride + value.stride;
    const bool grow = p.n > r;
    menu.deferred = grow && p.n <= floor;
    menu.maximum =
        std::max(0, std::min(p.n - std::min(r, floor), int(grow) + (r > 0)));
    menu.cost.fill(0.);
    if (!menu.maximum)
      return;
    // Residual R is the sum of incumbent key rounding errors times
    // their unmodified value factors, plus beta*k*residual^T.
    float *temp = terms.data();
    for (int j = 0; j < r; ++j) {
      key.unpack(temp, incumbents + j * stride);
      float *b = factors + j * (d + e);
      for (int l = 0; l < d; ++l)
        b[l] -= temp[l];
    }
    auto term = [&](int index, const uint8_t *src) {
      float *x = terms.data() + index * (2 * d + e);
      Atom a{x, x + d, x + d + e, 0.};
      key.unpack(a.key, src);
      value.unpack(a.value, src + key.stride);
      if (weights)
        for (int l = 0; l < d; ++l)
          a.weighted[l] = weights[l] * a.key[l];
      else
        a.weighted = a.key;
      a.cross =
          double(beta) * dot(a.weighted, k, d) * dot(a.value, residual, e);
      for (int j = 0; j < r; ++j) {
        const float *b = factors + j * (d + e);
        a.cross += double(dot(a.weighted, b, d)) * dot(a.value, b + d, e);
      }
      return a;
    };
    auto add_cost = [&](const Atom &a) { return product(a, a) + 2 * a.cross; };
    auto sub_cost = [&](const Atom &a) { return product(a, a) - 2 * a.cross; };
    double full = 0, stay = 0, donate = 0;
    if (grow) {
      auto added = term(0, grown);
      full = sub_cost(added);
      if (r) {
        auto old = term(1, incumbents + p.rotate * stride);
        auto replacement = term(2, rotated);
        // If the rotated column is itself donated, only the old
        // column is absent from the baseline reconstruction.
        stay = add_cost(old) + sub_cost(replacement) -
               2 * product(old, replacement);
        if (menu.maximum == 2) {
          if (p.discard == p.rotate)
            donate = add_cost(old);
          else {
            auto lost = term(3, incumbents + p.discard * stride);
            donate = stay + add_cost(lost) +
                     2 * (product(old, lost) - product(replacement, lost));
          }
        }
      }
    } else {
      auto lost = term(0, incumbents + p.discard * stride);
      stay = add_cost(lost);
    }
    if (!std::isfinite(full) || !std::isfinite(stay) || !std::isfinite(donate))
      throw std::overflow_error("nonfinite packed forecast");
    p.first = float(stay - full);
    p.second = menu.maximum == 2 ? float(donate - stay) : 0;
    menu.cost[1] = (stay - full) * menu.scale;
    menu.cost[2] = (donate - full) * menu.scale;
  }

  // Packing does not preserve monotone marginal costs. Solve the exact
  // fill problem, accounting for any mandatory cap removals first.
  template <class Plan> void solve(std::vector<Plan> &plans, int need) {
    if (need > h)
      throw std::logic_error("invalid rank overflow");
    // First maximize the number of successful admissions below the floor.
    int ordinary = 0;
    for (int i = 0; i < h; ++i)
      if (!menus[i].deferred)
        ordinary += menus[i].maximum - plans[i].drops;
    if (ordinary < need) {
      for (int i = 0; i < h; ++i)
        if (!menus[i].deferred)
          plans[i].drops = menus[i].maximum;
      need -= ordinary;
    } else {
      for (auto &m : menus)
        if (m.deferred)
          m.maximum = 0;
    }
    // Split monotone chains into individual prices. A strict discount
    // on the second removal makes the two a pair. At most one such pair
    // is partially used in any optimum.
    singles.clear();
    pairs.clear();
    for (int i = 0; i < h; ++i) {
      const auto &m = menus[i];
      const int start = plans[i].drops;
      if (m.maximum == start)
        continue;
      const double a = m.cost[start + 1] - m.cost[start];
      if (m.maximum == start + 2) {
        if (m.cost[2] < a + a) {
          pairs.push_back({m.cost[2], a, i});
          continue;
        }
        singles.push_back({std::max(a, m.cost[2] - a), i, 1});
      }
      singles.push_back({a, i, 0});
    }
    std::sort(singles.begin(), singles.end());
    std::sort(pairs.begin(), pairs.end());
    const int ns = int(singles.size()), np = int(pairs.size());
    prefix[0] = 0;
    for (int i = 0; i < std::min(ns, need); ++i)
      prefix[i + 1] = prefix[i] + singles[i].cost;
    // For a partial pair outside the selected prefix, use a suffix minimum.
    for (int i = np - 1; i >= 0; --i) {
      cheapest[i] = i;
      if (i + 1 < np && pairs[cheapest[i + 1]].first < pairs[i].first)
        cheapest[i] = cheapest[i + 1];
    }

    double best = std::numeric_limits<double>::infinity();
    int single_count = -1, pair_count = 0, partial = -1;
    auto consider = [&](int n, int full, int half, double cost) {
      if (n >= 0 && n <= ns && prefix[n] + cost < best) {
        best = prefix[n] + cost;
        single_count = n;
        pair_count = full;
        partial = half;
      }
    };
    double sum = 0, discount = 0;
    int inside = -1;
    for (int p = 0; p <= np && 2 * p <= need; ++p) {
      int n = need - 2 * p;
      consider(n, p, -1, sum);
      if (n == 0 || p == np)
        break;
      const int outside = cheapest[p];
      consider(n - 1, p, outside, sum + pairs[outside].first);
      sum += pairs[p].both;
      // If the partial pair is inside the cheapest p, take p+1 full
      // pairs and return the second removal of the best one inside.
      const double delta = pairs[p].first - pairs[p].both;
      if (inside < 0 || delta < discount) {
        discount = delta;
        inside = p;
      }
      consider(n - 1, p + 1, inside, sum + discount);
    }
    if (single_count < 0)
      throw std::logic_error("infeasible packet menu");
    for (int i = 0; i < single_count; ++i)
      ++plans[singles[i].head].drops;
    for (int i = 0; i < pair_count; ++i)
      plans[pairs[i].head].drops += 2;
    if (partial >= 0)
      plans[pairs[partial].head].drops += partial < pair_count ? -1 : 1;
  }
};
} // namespace wigra
