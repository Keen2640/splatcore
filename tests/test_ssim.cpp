// SSIM tests: identity, a brute-force reference, finite differences in double,
// thread determinism, float against double, and the training loss gradient
// through the rasterizer.
//
//   ./build/test_ssim          run the tests
//   ./build/test_ssim --time   also time the loss and its gradient
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>

#include "splat/rasterizer.hpp"
#include "splat/ssim.hpp"
#include "splat/synthetic.hpp"

using namespace splat;

static int g_failures = 0;
#define CHECK(cond, ...)                                     \
  do {                                                       \
    if (!(cond)) {                                           \
      std::printf("  FAIL %s:%d: ", __FILE__, __LINE__);     \
      std::printf(__VA_ARGS__);                              \
      std::printf("\n");                                     \
      ++g_failures;                                          \
    }                                                        \
  } while (0)

// A random image, and a noisy copy of it so SSIM is neither near 0 nor near 1.
static void image_pair(int w, int h, unsigned seed, Image<double>& x, Image<double>& y) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0, 1);
  x = Image<double>(w, h);
  y = Image<double>(w, h);
  for (std::size_t i = 0; i < x.data.size(); ++i) {
    y.data[i] = u(rng);
    x.data[i] = 0.6 * y.data[i] + 0.4 * u(rng);
  }
}

// Direct 11 x 11 sum at every pixel, on explicit zeros outside the image, with
// centered moments. It shares no code with the separable version.
static double ssim_reference(const Image<double>& x, const Image<double>& y) {
  const auto w = ssim_window<double>();
  auto at = [](const Image<double>& im, int px, int py, int c) {
    const bool inside = px >= 0 && px < im.width && py >= 0 && py < im.height;
    return inside ? im.data[3 * (std::size_t(py) * im.width + px) + c] : 0.0;
  };
  double total = 0;
  for (int py = 0; py < x.height; ++py)
    for (int px = 0; px < x.width; ++px)
      for (int c = 0; c < 3; ++c) {
        double mx = 0, my = 0, vx = 0, vy = 0, vxy = 0;
        for (int j = -5; j <= 5; ++j)
          for (int i = -5; i <= 5; ++i) {
            mx += w[i + 5] * w[j + 5] * at(x, px + i, py + j, c);
            my += w[i + 5] * w[j + 5] * at(y, px + i, py + j, c);
          }
        for (int j = -5; j <= 5; ++j)
          for (int i = -5; i <= 5; ++i) {
            const double dx = at(x, px + i, py + j, c) - mx, dy = at(y, px + i, py + j, c) - my;
            vx += w[i + 5] * w[j + 5] * dx * dx;
            vy += w[i + 5] * w[j + 5] * dy * dy;
            vxy += w[i + 5] * w[j + 5] * dx * dy;
          }
        const double c1 = 1e-4, c2 = 9e-4;
        total += (2 * mx * my + c1) * (2 * vxy + c2) / ((mx * mx + my * my + c1) * (vx + vy + c2));
      }
  return total / double(x.data.size());
}

static void test_identity_and_reference(ThreadPool& pool) {
  std::printf("[ssim] identity, symmetry and brute-force reference\n");
  // Narrower or shorter than the window, exactly the window, and one wider.
  const int sizes[][2] = {{40, 31}, {3, 40}, {40, 3}, {11, 11}, {12, 10}, {7, 5}, {1, 1}};
  for (auto& s : sizes) {
    Image<double> x, y;
    image_pair(s[0], s[1], 1, x, y);
    const double self = ssim(x, x, pool), v = ssim(x, y, pool), ref = ssim_reference(x, y);
    std::printf("  %2d x %2d  ssim(x,x)=%.15f  ssim(x,y)=%.6f  |ref diff|=%.1e\n", s[0], s[1], self, v,
                std::fabs(v - ref));
    CHECK(std::fabs(self - 1) < 1e-12, "ssim(x,x) = %.17g", self);
    CHECK(std::fabs(v - ref) < 1e-10, "differs from reference by %.3e", std::fabs(v - ref));
    CHECK(std::fabs(v - ssim(y, x, pool)) < 1e-12, "not symmetric");
  }
}

static void test_finite_difference(ThreadPool& pool) {
  std::printf("[ssim] analytic gradient vs central finite differences (double)\n");
  // 17 x 13 has border and interior pixels; 7 x 5 is smaller than the window.
  const int sizes[][2] = {{17, 13}, {7, 5}};
  for (auto& s : sizes) {
    Image<double> x, y, grad;
    image_pair(s[0], s[1], 2, x, y);
    ssim(x, y, pool, &grad);
    const double eps = 1e-6;
    double num2 = 0, diff2 = 0, worst = 0;
    for (std::size_t i = 0; i < x.data.size(); ++i) {
      const double old = x.data[i];
      x.data[i] = old + eps;
      const double lp = ssim(x, y, pool);
      x.data[i] = old - eps;
      const double lm = ssim(x, y, pool);
      x.data[i] = old;
      const double fd = (lp - lm) / (2 * eps);
      num2 += fd * fd;
      diff2 += (fd - grad.data[i]) * (fd - grad.data[i]);
      worst = std::max(worst, std::fabs(fd - grad.data[i]));
    }
    const double rel = std::sqrt(diff2 / std::max(num2, 1e-30));
    std::printf("  %2d x %2d  values=%3zu  relative L2 error=%.2e  worst entry=%.2e\n", s[0], s[1], x.data.size(),
                rel, worst);
    CHECK(rel < 1e-6, "gradient relative error %.3e", rel);
  }
}

static void test_threads_and_float(ThreadPool& pool) {
  std::printf("[ssim] same result for 1 and 8 threads; float agrees with double\n");
  Image<double> x, y, g1, g8;
  image_pair(96, 64, 3, x, y);
  ThreadPool one(1);
  const double a = ssim(x, y, one, &g1), b = ssim(x, y, pool, &g8);
  CHECK(a == b && g1.data == g8.data, "thread count changes the result");

  Image<float> xf(x.width, x.height), yf(x.width, x.height), gf;
  xf.data.assign(x.data.begin(), x.data.end());
  yf.data.assign(y.data.begin(), y.data.end());
  const double f = ssim(xf, yf, pool, &gf);
  double num2 = 0, diff2 = 0;
  for (std::size_t i = 0; i < g1.data.size(); ++i) {
    num2 += g1.data[i] * g1.data[i];
    diff2 += (gf.data[i] - g1.data[i]) * (gf.data[i] - g1.data[i]);
  }
  const double rel = std::sqrt(diff2 / num2);
  std::printf("  float vs double: value diff %.1e, gradient relative L2 diff %.1e\n", std::fabs(f - a), rel);
  CHECK(std::fabs(f - a) < 1e-5 && rel < 1e-3, "float drifts from double");
}

// The training loss (1 - w) L1 + w (1 - SSIM) of a render, differentiated all
// the way to the Gaussian parameters.
static void test_training_loss_gradient(ThreadPool& pool) {
  std::printf("[loss] L1 + D-SSIM through the rasterizer vs central finite differences (double)\n");
  Gaussians<double> g = random_gaussians<double>(24, 0.6, 0.12, 3), other = random_gaussians<double>(24, 0.6, 0.12, 9);
  for (auto* s : {&g, &other})
    for (std::size_t i = 0; i < s->size(); ++i) s->mean[3 * i + 2] += 3.0;
  const auto cam = Camera<float>::look_at({0.3f, -0.2f, 0}, {0, 0, 3}, {0, -1, 0}, 0.8f, 48, 40).cast<double>();
  RasterSettings<double> rs;
  rs.background = {0.2, 0.4, 0.6};
  const double weight = 0.2;

  Image<double> target, img;
  ForwardState<double> st;
  render_forward(other, cam, rs, pool, target, st);
  // Returns the loss; fills dimg with dL/dimage if given. st keeps this render.
  auto loss = [&](Image<double>* dimg) {
    render_forward(g, cam, rs, pool, img, st);
    const double n = double(img.data.size());
    Image<double> d(img.width, img.height);
    double l1 = 0;
    for (std::size_t i = 0; i < img.data.size(); ++i) {
      const double e = img.data[i] - target.data[i];
      l1 += std::fabs(e) / n;
      d.data[i] = (e > 0 ? 1 / n : (e < 0 ? -1 / n : 0.0));
    }
    const double dssim = add_dssim(img, target, weight, pool, d);
    if (dimg) *dimg = d;
    return (1 - weight) * l1 + weight * dssim;
  };

  Image<double> dimg;
  loss(&dimg);
  Gaussians<double> grad;
  render_backward(g, cam, rs, pool, st, dimg, grad);

  const char* names[5] = {"mean", "log_scale", "quat", "opacity", "color"};
  auto groups = g.groups();
  auto ggroups = grad.groups();
  const double eps = 1e-6;
  for (int k = 0; k < 5; ++k) {
    auto& p = *groups[k];
    double num2 = 0, diff2 = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
      const double old = p[i];
      p[i] = old + eps;
      const double lp = loss(nullptr);
      p[i] = old - eps;
      const double lm = loss(nullptr);
      p[i] = old;
      const double fd = (lp - lm) / (2 * eps);
      num2 += fd * fd;
      diff2 += (fd - (*ggroups[k])[i]) * (fd - (*ggroups[k])[i]);
    }
    const double rel = std::sqrt(diff2 / std::max(num2, 1e-30));
    std::printf("  %-10s params=%3zu  relative L2 error=%.2e\n", names[k], p.size(), rel);
    CHECK(num2 > 0 && rel < 1e-5, "%s gradient relative error %.3e", names[k], rel);
  }
}

static void time_loss() {
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  std::printf("[time] float SSIM, median of 21 runs, ms\n");
  const int sizes[][2] = {{256, 192}, {640, 480}};
  for (auto& s : sizes)
    for (unsigned threads : {1u, hw}) {
      ThreadPool pool(threads);
      Image<double> x, y;
      image_pair(s[0], s[1], 4, x, y);
      Image<float> xf(s[0], s[1]), yf(s[0], s[1]), g;
      xf.data.assign(x.data.begin(), x.data.end());
      yf.data.assign(y.data.begin(), y.data.end());
      double ms[2];
      for (int with_grad = 0; with_grad < 2; ++with_grad) {
        std::vector<double> t(21);
        for (double& v : t) {
          const auto t0 = std::chrono::steady_clock::now();
          volatile double r = ssim(xf, yf, pool, with_grad ? &g : nullptr);
          (void)r;
          v = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::nth_element(t.begin(), t.begin() + 10, t.end());
        ms[with_grad] = t[10];
      }
      std::printf("  %d x %d  threads=%u  value %.2f  value+gradient %.2f\n", s[0], s[1], threads, ms[0], ms[1]);
    }
}

int main(int argc, char** argv) {
  ThreadPool pool(8);
  test_identity_and_reference(pool);
  test_finite_difference(pool);
  test_threads_and_float(pool);
  test_training_loss_gradient(pool);
  if (argc > 1 && !std::strcmp(argv[1], "--time")) time_loss();
  if (g_failures) {
    std::printf("\n%d check(s) FAILED\n", g_failures);
    return 1;
  }
  std::printf("\nall tests passed\n");
  return 0;
}
