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
  struct Offer {
    double price;
    // Orders 0 and 1 are single increments. Orders 2 and 3 form a
    // discounted pair, adjacent even if other heads have the same price.
    int head, order;
    bool operator<(const Offer &b) const {
      return std::tuple(price, order >= 2, head, order) <
             std::tuple(b.price, b.order >= 2, b.head, b.order);
    }
  };
  std::vector<Offer> offers;

  double product(const Atom &a, const Atom &b) const {
    return double(dot(a.weighted, b.key, d)) * dot(a.value, b.value, e);
  }

public:
  PacketPrices(int heads, int keys, int values)
      : h(heads), d(keys), e(values), menus(h), terms(4 * (2 * d + e) + d + e) {
    offers.reserve(2 * h);
  }
  size_t bytes_used() const {
    return bytes(menus) + bytes(terms) + bytes(offers);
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
    // Replace each discounted pair by two copies of its average.
    // Use twice the price throughout selection. At most one pair
    // straddles the boundary of the cheapest "need" increments.
    offers.clear();
    for (int i = 0; i < h; ++i) {
      const auto &m = menus[i];
      const int start = plans[i].drops;
      if (m.maximum == start)
        continue;
      const double a = m.cost[start + 1] - m.cost[start];
      if (m.maximum == start + 2) {
        const double both = m.cost[2];
        if (both < a + a) {
          offers.push_back({both, i, 2});
          offers.push_back({both, i, 3});
          continue;
        }
        const double b = std::max(a, both - a);
        offers.push_back({b + b, i, 1});
      }
      offers.push_back({a + a, i, 0});
    }
    if (need < 0 || need > int(offers.size()))
      throw std::logic_error("infeasible packet menu");
    if (!need)
      return;
    auto begin = offers.begin(), end = offers.end(), cut = begin + need;
    if (cut != end)
      std::nth_element(begin, cut, end);
    for (auto it = begin; it != cut; ++it)
      ++plans[it->head].drops;
    // A split occurs exactly when the first unselected price in
    // sorted order is the second copy of a pair.
    if (cut == end || cut->order != 3)
      return;

    // A split pair pays its true first price. Start without the
    // split offer. Add one outside increment,
    // or take the whole boundary pair and undo one inside increment.
    const int split = cut->head;
    --plans[split].drops;
    const Offer *up = nullptr, *down = nullptr;
    int outside = split, inside = -1;
    auto first = [&](int i) { return menus[i].cost[1]; };
    auto both = [&](int i) { return menus[i].cost[2]; };
    auto undo = [&](int i) { return first(i) - both(i); };
    auto prefer = [&](double a, int i, double b, int j) {
      return std::tuple(a, both(i), i) < std::tuple(b, both(j), j);
    };
    for (auto it = cut; it != end; ++it) {
      const int i = it->head;
      if (it->order < 2) {
        if (!up || *it < *up)
          up = &*it;
      } else if (it->order == 2 &&
                 prefer(first(i), i, first(outside), outside)) {
        outside = i;
      }
    }
    for (auto it = begin; it != cut; ++it) {
      const int i = it->head;
      if (it->order < 2) {
        if (!down || *down < *it)
          down = &*it;
      } else if (it->order == 3 &&
                 (inside < 0 || prefer(undo(i), i, undo(inside), inside))) {
        inside = i;
      }
    }
    // Break equal costs in favor of fewer cuts from discounted pairs.
    int head = outside;
    double best = first(outside) + first(outside);
    if (up && up->price <= best) {
      best = up->price;
      head = up->head;
    }
    int give = -1;
    if (inside >= 0) {
      double delta = both(split) + undo(inside);
      if (delta + delta < best) {
        best = delta + delta;
        give = inside;
      }
    }
    if (down && both(split) + both(split) - down->price < best)
      give = down->head;
    if (give < 0)
      ++plans[head].drops;
    else {
      plans[split].drops += 2;
      --plans[give].drops;
    }
  }
};
} // namespace wigra
