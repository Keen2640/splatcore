// Correctness tests for the rasterizer.
//  * forward: closed-form single-Gaussian cases, background, occlusion order
//  * determinism across thread counts
//  * backward: central finite differences in double precision for every
//    parameter of every Gaussian in a multi-tile scene with overlaps
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

#include "splat/rasterizer.hpp"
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

template <class T> Camera<T> front_camera(int w, int h) {
  Camera<T> c;  // identity pose: looking down +z from the origin
  c.fx = c.fy = T(w);
  c.cx = T(0.5) * w;
  c.cy = T(0.5) * h;
  c.width = w;
  c.height = h;
  return c;
}

static void test_single_gaussian_closed_form() {
  std::printf("[forward] single isotropic Gaussian matches closed form\n");
  ThreadPool pool(4);
  Gaussians<double> g;
  g.resize(1);
  g.mean = {0, 0, 4};
  g.log_scale = {std::log(0.1), std::log(0.1), std::log(0.1)};
  g.quat = {1, 0, 0, 0};
  g.opacity_logit = {logit(0.8)};
  g.color_logit = {logit(0.9), logit(0.5), logit(0.2)};
  auto cam = front_camera<double>(64, 48);
  RasterSettings<double> rs;
  rs.background = {0.1, 0.2, 0.3};
  Image<double> img;
  ForwardState<double> st;
  render_forward(g, cam, rs, pool, img, st);

  // Isotropic: screen-space sigma^2 = (f * s / z)^2 + low_pass.
  const double sig2 = std::pow(64.0 * 0.1 / 4.0, 2) + rs.low_pass;
  double max_err = 0;
  for (int py = 0; py < 48; ++py)
    for (int px = 0; px < 64; ++px) {
      const double dx = px + 0.5 - 32, dy = py + 0.5 - 24;
      double a = 0.8 * std::exp(-0.5 * (dx * dx + dy * dy) / sig2);
      if (a < rs.min_alpha) a = 0;
      const double ref = a * 0.9 + (1 - a) * 0.1;
      max_err = std::max(max_err, std::fabs(img.data[3 * (py * 64 + px)] - ref));
    }
  std::printf("  max abs error vs closed form: %.2e\n", max_err);
  CHECK(max_err < 1e-9, "max error %.3e", max_err);
}

static void test_empty_and_behind_camera() {
  std::printf("[forward] behind-camera Gaussians are culled, background shows\n");
  ThreadPool pool(2);
  Gaussians<float> g = random_gaussians<float>(50, 0.5f, 0.1f, 7);
  for (std::size_t i = 0; i < g.size(); ++i) g.mean[3 * i + 2] -= 5;  // all at z < 0
  auto cam = front_camera<float>(40, 30);
  RasterSettings<float> rs;
  rs.background = {0.25f, 0.5f, 0.75f};
  Image<float> img;
  ForwardState<float> st;
  render_forward(g, cam, rs, pool, img, st);
  CHECK(st.num_visible == 0, "visible = %zu", st.num_visible);
  bool ok = true;
  for (std::size_t p = 0; p < img.data.size(); p += 3)
    ok &= img.data[p] == 0.25f && img.data[p + 1] == 0.5f && img.data[p + 2] == 0.75f;
  CHECK(ok, "background mismatch");
}

static void test_occlusion_order() {
  std::printf("[forward] nearer opaque Gaussian wins regardless of input order\n");
  ThreadPool pool(2);
  Gaussians<double> g;
  g.resize(2);
  // index 0 is FAR and red, index 1 is NEAR and green.
  g.mean = {0, 0, 6, 0, 0, 3};
  for (int k = 0; k < 6; ++k) g.log_scale[k] = std::log(0.3);
  g.quat = {1, 0, 0, 0, 1, 0, 0, 0};
  g.opacity_logit = {logit(0.98), logit(0.98)};
  g.color_logit = {logit(0.99), logit(0.01), logit(0.01), logit(0.01), logit(0.99), logit(0.01)};
  auto cam = front_camera<double>(32, 32);
  Image<double> img;
  ForwardState<double> st;
  render_forward(g, cam, RasterSettings<double>{}, pool, img, st);
  const std::size_t c = 3 * (16 * 32 + 16);
  std::printf("  center pixel rgb = (%.3f, %.3f, %.3f)\n", img.data[c], img.data[c + 1], img.data[c + 2]);
  CHECK(img.data[c + 1] > 0.9 && img.data[c] < 0.1, "near green should dominate");
}

static void test_thread_determinism() {
  std::printf("[forward] identical output for 1 and 8 threads\n");
  Gaussians<float> g = random_gaussians<float>(3000, 1.0f, 0.06f, 11);
  auto cam = Camera<float>::look_at({0, -1, -3.5f}, {0, 0, 0}, {0, -1, 0}, 0.9f, 200, 150);
  ThreadPool p1(1), p8(8);
  Image<float> a, b;
  ForwardState<float> sa, sb;
  render_forward(g, cam, RasterSettings<float>{}, p1, a, sa);
  render_forward(g, cam, RasterSettings<float>{}, p8, b, sb);
  CHECK(a.data == b.data, "outputs differ");
}

// L = sum(w * image) for fixed random w, so dL/dimage = w exactly.
static double weighted_loss(const Gaussians<double>& g, const Camera<double>& cam, const RasterSettings<double>& rs,
                            ThreadPool& pool, const std::vector<double>& w) {
  Image<double> img;
  ForwardState<double> st;
  render_forward(g, cam, rs, pool, img, st);
  double s = 0;
  for (std::size_t i = 0; i < w.size(); ++i) s += w[i] * img.data[i];
  return s;
}

static void test_gradients_finite_difference() {
  std::printf("[backward] analytic gradients vs central finite differences (double)\n");
  ThreadPool pool(8);
  // A crowded multi-tile scene with rotated, anisotropic, overlapping Gaussians.
  Gaussians<double> g = random_gaussians<double>(24, 0.6, 0.12, 3);
  for (std::size_t i = 0; i < g.size(); ++i) {
    g.mean[3 * i + 2] += 3.0;
    g.log_scale[3 * i] += std::log(1.8);  // stretch one axis
  }
  auto cam = Camera<float>::look_at({0.3f, -0.2f, 0}, {0, 0, 3}, {0, -1, 0}, 0.8f, 48, 40).cast<double>();
  RasterSettings<double> rs;
  rs.background = {0.2, 0.4, 0.6};

  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-1, 1);
  std::vector<double> w(std::size_t(cam.width) * cam.height * 3);
  for (auto& x : w) x = u(rng);

  Image<double> img, dimg(cam.width, cam.height);
  ForwardState<double> st;
  render_forward(g, cam, rs, pool, img, st);
  dimg.data = w;
  Gaussians<double> grad;
  render_backward(g, cam, rs, pool, st, dimg, grad);
  std::printf("  %zu of %zu Gaussians visible, %zu tile entries\n", st.num_visible, g.size(), st.tile_list.size());

  const char* names[5] = {"mean", "log_scale", "quat", "opacity", "color"};
  auto groups = g.groups();
  auto ggroups = grad.groups();
  const double eps = 1e-6;
  for (int k = 0; k < 5; ++k) {
    auto& p = *groups[k];
    const auto& an = *ggroups[k];
    double num2 = 0, diff2 = 0, worst = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
      const double old = p[i];
      p[i] = old + eps;
      const double lp = weighted_loss(g, cam, rs, pool, w);
      p[i] = old - eps;
      const double lm = weighted_loss(g, cam, rs, pool, w);
      p[i] = old;
      const double fd = (lp - lm) / (2 * eps);
      num2 += fd * fd;
      diff2 += (fd - an[i]) * (fd - an[i]);
      worst = std::max(worst, std::fabs(fd - an[i]) / std::max(1e-3, std::fabs(fd) + std::fabs(an[i])));
    }
    const double rel = std::sqrt(diff2 / std::max(num2, 1e-30));
    std::printf("  %-10s params=%3zu  relative L2 error=%.2e  worst entry=%.2e\n", names[k], p.size(), rel, worst);
    CHECK(rel < 1e-5, "%s gradient relative error %.3e", names[k], rel);
  }
}

int main() {
  test_single_gaussian_closed_form();
  test_empty_and_behind_camera();
  test_occlusion_order();
  test_thread_determinism();
  test_gradients_finite_difference();
  if (g_failures) {
    std::printf("\n%d check(s) FAILED\n", g_failures);
    return 1;
  }
  std::printf("\nall tests passed\n");
  return 0;
}
