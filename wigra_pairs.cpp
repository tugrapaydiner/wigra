// Lloyd fitting and nearest labels for independent two-coordinate codebooks.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace py = pybind11;
namespace {
using Input = py::array_t<float, py::array::c_style>;
using Byte = std::uint8_t;
using List = std::vector<float>;
struct Point {
  float x, y;
};

constexpr int lanes = 16;
constexpr float infinity = std::numeric_limits<float>::infinity();

void check(const Input &a) {
  if (a.ndim() != 3 || a.shape(2) != 2 || a.shape(1) < 1 ||
      a.shape(1) > (1 << 22) || a.shape(0) < 1 || a.shape(0) > 65536 ||
      reinterpret_cast<std::uintptr_t>(a.data()) % alignof(float) ||
      !std::all_of(a.data(), a.data() + a.size(),
                   [](float x) { return std::abs(x) <= 1.e8f; }))
    throw py::value_error("expected finite pair-major FP32 data");
}

struct Samples {
  int n;
  List x, y, error;
  std::vector<Byte> assignment;

  Samples(int n, const float *a) : n(n), x(n), y(n), error(n), assignment(n) {
    for (int i = 0; i < n; ++i) {
      x[i] = a[2 * i];
      y[i] = a[2 * i + 1];
    }
  }
  float distance(int i, Point c) const {
    float dx = x[i] - c.x, dy = y[i] - c.y;
    return dx * dx + dy * dy;
  }

  // A strict comparison leaves ties at the smallest label.
  void nearest(const std::vector<Point> &centers) {
    int k = static_cast<int>(centers.size());
    int start = 0;
    for (; start + lanes <= n; start += lanes) {
#ifdef __AVX512F__
      auto a = _mm512_loadu_ps(x.data() + start);
      auto b = _mm512_loadu_ps(y.data() + start);
      __m512 best = _mm512_set1_ps(infinity);
      __m512i code = _mm512_setzero_si512();
      for (int j = 0; j < k; ++j) {
        auto dx = _mm512_sub_ps(a, _mm512_set1_ps(centers[j].x));
        auto dy = _mm512_sub_ps(b, _mm512_set1_ps(centers[j].y));
        auto value =
            _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
        auto win = _mm512_cmp_ps_mask(value, best, _CMP_LT_OQ);
        code = _mm512_mask_set1_epi32(code, win, j);
        best = _mm512_mask_mov_ps(best, win, value);
      }
      _mm512_storeu_ps(error.data() + start, best);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(assignment.data() + start),
                       _mm512_cvtepi32_epi8(code));
#else
      float best[lanes];
      int code[lanes] = {};
      std::fill_n(best, lanes, infinity);
      for (int j = 0; j < k; ++j) {
        for (int r = 0; r < lanes; ++r) {
          float value = distance(start + r, centers[j]);
          bool take = value < best[r];
          best[r] = take ? value : best[r];
          code[r] = take ? j : code[r];
        }
      }
      for (int r = 0; r < lanes; ++r) {
        error[start + r] = best[r];
        assignment[start + r] = static_cast<Byte>(code[r]);
      }
#endif
    }
    for (int i = start; i < n; ++i) {
      error[i] = infinity;
      for (int j = 0; j < k; ++j) {
        float value = distance(i, centers[j]);
        if (value < error[i]) {
          error[i] = value;
          assignment[i] = static_cast<Byte>(j);
        }
      }
    }
  }

  std::vector<Point> seed(int k, std::mt19937_64 &gen) {
    auto toss = [&]() { return double(gen() >> 11) * 0x1p-53; };
    int first = static_cast<int>(toss() * n);
    std::vector<Point> centers{{x[first], y[first]}};
    int tries = 2 + static_cast<int>(std::log(k));
    List trial(n), saved(n);
    std::vector<double> cdf(n);
    for (int i = 0; i < n; ++i)
      error[i] = distance(i, centers[0]);
    for (int j = 1; j < k; ++j) {
      double total = 0;
      for (int i = 0; i < n; ++i)
        cdf[i] = total += error[i];
      double best = infinity;
      Point chosen{};
      for (int m = 0; m < tries; ++m) {
        auto it = std::upper_bound(cdf.begin(), cdf.end(), total * toss());
        int id = it == cdf.end() ? n - 1 : static_cast<int>(it - cdf.begin());
        Point c{x[id], y[id]};
        for (int i = 0; i < n; ++i)
          trial[i] = std::min(error[i], distance(i, c));
        double cost = std::accumulate(trial.begin(), trial.end(), 0.);
        if (cost < best) {
          best = cost;
          chosen = c;
          saved.swap(trial);
        }
      }
      centers.push_back(chosen);
      error.swap(saved);
    }
    return centers;
  }

  double fit(std::vector<Point> &c, int steps) {
    const int k = static_cast<int>(c.size());
    std::vector<int> hits(k);
    std::vector<Point> sum(k);
    for (int iter = 0; iter < steps; ++iter) {
      nearest(c);
      std::fill(hits.begin(), hits.end(), 0);
      std::fill(sum.begin(), sum.end(), Point{});
      for (int i = 0; i < n; ++i) {
        int j = assignment[i];
        ++hits[j];
        sum[j].x += x[i];
        sum[j].y += y[i];
      }
      double motion = 0., magnitude = 0.;
      for (int j = 0; j < k; ++j) {
        if (hits[j]) {
          sum[j].x /= hits[j];
          sum[j].y /= hits[j];
        } else {
          auto it = std::max_element(error.begin(), error.end());
          int i = static_cast<int>(it - error.begin());
          sum[j] = {x[i], y[i]};
          *it = -1;
        }
        const auto dx = c[j].x - sum[j].x, dy = c[j].y - sum[j].y;
        motion += dx * dx + dy * dy;
        magnitude += c[j].x * c[j].x + c[j].y * c[j].y;
      }
      c.swap(sum);
      if (motion <= 1.e-8 * magnitude)
        break;
    }
    nearest(c);
    return std::accumulate(error.begin(), error.end(), 0.) / n;
  }
};

py::tuple learn(Input x, int bits, int restarts, int steps,
                std::uint64_t seed) {
  check(x);
  if ((bits != 1 && bits != 2 && bits != 4 && bits != 8) ||
      x.shape(1) < (1 << bits) || restarts < 1 || restarts > 32 || steps < 1 ||
      steps > 1000)
    throw py::value_error("unsupported codebook fit");
  int p = x.shape(0), n = x.shape(1), k = 1 << bits;
  Input result({p, k, 2});
  py::array_t<double> costs(p);
  {
    py::gil_scoped_release release;
    for (int row = 0; row < p; ++row) {
      Samples s(n, x.data() + std::size_t(row) * n * 2);
      std::mt19937_64 engine(seed + row);
      auto *dest = result.mutable_data() + std::size_t(row) * k * 2;
      double best = infinity;
      for (int r = 0; r < restarts; ++r) {
        auto c = s.seed(k, engine);
        double loss = s.fit(c, steps);
        if (loss < best) {
          best = loss;
          for (int j = 0; j < k; ++j) {
            dest[2 * j] = c[j].x;
            dest[2 * j + 1] = c[j].y;
          }
        }
      }
      costs.mutable_data()[row] = best;
    }
  }
  return py::make_tuple(result, costs);
}

py::array_t<Byte> assign(Input x, Input book) {
  check(x);
  check(book);
  if (x.shape(0) != book.shape(0) || book.shape(1) > 256)
    throw py::value_error("incompatible pair codebooks");
  int p = x.shape(0), n = x.shape(1), k = book.shape(1);
  py::array_t<Byte> codes({p, n});
  {
    py::gil_scoped_release release;
    std::vector<Point> centers(k);
    for (int row = 0; row < p; ++row) {
      Samples s(n, x.data() + std::size_t(row) * n * 2);
      const float *c = book.data() + std::size_t(row) * k * 2;
      for (int j = 0; j < k; ++j)
        centers[j] = {c[2 * j], c[2 * j + 1]};
      s.nearest(centers);
      std::copy_n(s.assignment.data(), n,
                  codes.mutable_data() + std::size_t(row) * n);
    }
  }
  return codes;
}
} // namespace

PYBIND11_MODULE(_wigra_pairs, m) {
  m.doc() = "Two-coordinate codebook fitting and label selection.";
  m.def("learn", &learn, py::arg("samples").noconvert(), py::arg("bits"),
        py::arg("restarts"), py::arg("steps"), py::arg("seed"));
  m.def("assign", &assign, py::arg("samples").noconvert(),
        py::arg("centers").noconvert());
}
