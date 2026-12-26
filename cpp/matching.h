#pragma once

#include "codec.h"
#include <array>
#include <utility>

namespace wigra {

// A singleton discards column j. A plane keeps its leading direction in i
// and discards the other direction at j. Always i <= j.
struct Cut {
  double loss;
  float cross;
  // Widths are bounded by 4096. Keep each menu entry to 16 bytes.
  uint16_t i, j;

  Cut(int i, int j, double loss, float cross)
      : loss(loss), cross(cross), i(i), j(j) {}

  bool touches(int index) const { return index == i || index == j; }

  std::pair<float, float> axis(const float *energy) const {
    const double d = double(energy[i]) - energy[j], b = 2. * cross;
    if (!b)
      return d >= 0 ? std::pair{1.f, 0.f} : std::pair{0.f, 1.f};
    const double gap = std::sqrt(d * d + b * b);
    const double c = d >= 0 ? d + gap : b, s = d >= 0 ? b : gap - d;
    const double inv = 1 / std::sqrt(c * c + s * s);
    return {float(c * inv), float(s * inv)};
  }
};

struct Replacement {
  uint16_t keep, drop;
  int row;
};

// The best one-cut and two-cut actions need not be nested. Only three
// alternative replacements survive past the end of the head's update.
class Matching {
  std::vector<Cut> menu;
  std::vector<Replacement> changes;

  struct Two {
    const Cut *first = nullptr, *second = nullptr;
    void consider(const Cut &cut) {
      if (!first || cut.loss < first->loss) {
        second = first;
        first = &cut;
      } else if (!second || cut.loss < second->loss)
        second = &cut;
    }
  };

public:
  const bool residents;

  Matching(int heads, int upper, bool paired)
      : changes(3 * heads), residents(paired) {
    menu.reserve(2 * upper + 1 + (paired ? upper / 2 : 0));
  }

  size_t bytes_used() const { return bytes(menu) + bytes(changes); }

  // For a cheapest cut e, either an optimum includes e or its two
  // supports meet opposite ends of e. On either side at most one
  // neighbor can conflict with the opposite cut.
  static std::array<const Cut *, 3> solve(const std::vector<Cut> &cuts,
                                          bool donate) {
    if (cuts.empty())
      throw std::logic_error("empty removal menu");
    const auto *best = &*std::min_element(
        cuts.begin(), cuts.end(),
        [](const Cut &a, const Cut &b) { return a.loss < b.loss; });
    std::array<const Cut *, 3> chosen{best, nullptr, nullptr};
    if (!donate)
      return chosen;
    double joint = std::numeric_limits<double>::infinity();
    auto take = [&](const Cut *x, const Cut *y) {
      if (x->loss + y->loss < joint) {
        joint = x->loss + y->loss;
        chosen[1] = x;
        chosen[2] = y;
      }
    };
    Two left, right;
    for (const auto &cut : cuts) {
      const bool a = cut.touches(best->i), b = cut.touches(best->j);
      if (!a && !b)
        take(best, &cut);
      else if (a != b)
        (a ? left : right).consider(cut);
    }
    for (auto x : {left.first, left.second})
      for (auto y : {right.first, right.second})
        if (x && y && !x->touches(y->i) && !x->touches(y->j))
          take(x, y);
    if (!chosen[1])
      throw std::logic_error("no disjoint removal");
    return chosen;
  }

  template <class InnerProduct, class Stage>
  void plan(int head, int n, bool grew, bool donate, const float *energy,
            float *costs, InnerProduct inner, Stage stage) {
    menu.clear();
    auto plane = [&](int i, int j) {
      const double a = energy[i], b = energy[j], c = inner(i, j);
      const double d = a - b, top = (a + b + std::sqrt(d * d + 4 * c * c)) / 2;
      const double loss = top > 0 ? std::max(0., (a * b - c * c) / top) : 0.;
      menu.push_back({i, j, loss, float(c)});
    };
    // When no new column arrives, use the last resident as the hub
    // only in the policy that permits resident-resident comparisons.
    if (grew || residents)
      for (int i = 0; i + 1 < n; ++i)
        plane(i, n - 1);
    if (residents)
      for (int i = 0; i + 2 < n; i += 2)
        plane(i, i + 1);
    for (int i = 0; i < n; ++i)
      menu.push_back({i, i, energy[i], 0});

    auto chosen = solve(menu, donate);
    costs[0] = float(chosen[0]->loss);
    if (donate)
      costs[1] = float(chosen[1]->loss + chosen[2]->loss - chosen[0]->loss);
    for (int k = 0; k < (donate ? 3 : 1); ++k) {
      const auto &cut = *chosen[k];
      // If the cheapest cut is also in the optimal pair, encode it once.
      const bool reuse = k && chosen[k] == chosen[0];
      changes[3 * head + k] = {cut.i, cut.j, reuse ? 1 : k + 1};
      if (!reuse && cut.i != cut.j) {
        auto [c, s] = cut.axis(energy);
        stage(k + 1, cut.i, cut.j, c, s);
      }
    }
  }

  // Scatter the replacements before compacting either removed column.
  int apply(int head, int drops, int r, uint8_t *data, const uint8_t *staged,
            int heads, int stride) const {
    int removed[2] = {};
    for (int k = 0; k < drops; ++k) {
      int index = drops - 1 + k;
      auto [i, j, row] = changes[3 * head + index];
      if (i != j)
        std::memcpy(data + i * stride, staged + (head + row * heads) * stride,
                    stride);
      removed[k] = j;
    }
    if (drops == 2 && removed[0] < removed[1])
      std::swap(removed[0], removed[1]);
    // An innovation, when present, is still in staging. If it survives it
    // will be appended in the expansion pass of the shared allocator.
    for (int k = 0; k < drops; ++k) {
      int j = removed[k];
      if (j < r) {
        --r;
        if (j < r)
          std::memmove(data + j * stride, data + (j + 1) * stride,
                       size_t(r - j) * stride);
      }
    }
    return r;
  }
};
} // namespace wigra
