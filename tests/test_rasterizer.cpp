// Correctness tests for the rasterizer.
//  * forward: closed-form single-Gaussian cases, background, occlusion order
//  * determinism across thread counts
//  * radix depth sort: same result as std::stable_sort
//  * tile binning: same lists as a serial reference
//  * backward: central finite differences in double precision for every
//    parameter of every Gaussian in a multi-tile scene with overlaps
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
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

template <class K> static void check_radix(const char* what, std::size_t n, int distinct) {
  std::mt19937_64 rng(n + 31 * std::size_t(distinct));
  std::vector<K> values(static_cast<std::size_t>(distinct));
  for (auto& v : values) v = K(rng());
  std::vector<SortItem<K>> input(n);
  for (std::size_t i = 0; i < n; ++i)
    input[i] = {distinct > 0 ? values[rng() % values.size()] : K(rng()), uint32_t(i)};
  auto want = input;
  std::stable_sort(want.begin(), want.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
  for (unsigned threads : {1u, 2u, 8u}) {
    ThreadPool pool(threads);
    // min_block 1 forces one block per thread; the default is what render uses.
    for (std::size_t min_block : {std::size_t(1), std::size_t(1) << 16}) {
      auto got = input;
      std::vector<SortItem<K>> scratch;
      radix_sort(got, scratch, pool, min_block);
      bool same = got.size() == n;
      for (std::size_t i = 0; same && i < n; ++i) same = got[i].key == want[i].key && got[i].id == want[i].id;
      CHECK(same, "%s: n=%zu distinct=%d threads=%u min_block=%zu differs from stable_sort", what, n, distinct,
            threads, min_block);
    }
  }
}

static void test_radix_sort() {
  std::printf("[sort] radix sort matches std::stable_sort at 1, 2 and 8 threads\n");
  // distinct = 0: random keys; 1: all equal (every pass skipped); 7: long runs
  // of duplicates, which only come out in id order if every pass is stable.
  for (std::size_t n : {0u, 1u, 2u, 1000u, 200003u})
    for (int distinct : {0, 1, 7, 5000}) {
      check_radix<uint32_t>("32-bit", n, distinct);
      check_radix<uint64_t>("64-bit", n, distinct);
    }

  std::printf("[sort] float keys keep the order of floats and doubles\n");
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<double> ascending = {-inf, -1e30, -2.5, -1.0, -1e-30, 0.0, 1e-30, 0.2, 1.0, 1.000001, 1e30, inf};
  for (std::size_t i = 0; i + 1 < ascending.size(); ++i) {
    CHECK(float_key(float(ascending[i])) < float_key(float(ascending[i + 1])), "float order at %zu", i);
    CHECK(float_key(ascending[i]) < float_key(ascending[i + 1]), "double order at %zu", i);
  }
  CHECK(float_key(-0.0f) == float_key(0.0f) && float_key(-0.0) == float_key(0.0), "signed zeros differ");
}

static void test_depth_ties() {
  std::printf("[forward] tile lists are ordered by depth, then id\n");
  Gaussians<float> g = random_gaussians<float>(20000, 1.0f, 0.02f, 13);
  // Identity camera: depth is exactly mean.z, so five planes give many ties.
  for (std::size_t i = 0; i < g.size(); ++i) g.mean[3 * i + 2] = 3.0f + 0.25f * float(i % 5);
  auto cam = front_camera<float>(96, 64);
  ThreadPool pool(8);
  Image<float> img;
  ForwardState<float> st;
  render_forward(g, cam, RasterSettings<float>{}, pool, img, st);
  CHECK(st.num_visible > 10000, "too few visible to produce many ties: %zu", st.num_visible);
  bool ordered = true;
  for (std::size_t t = 0; t + 1 < st.tile_offset.size(); ++t)
    for (uint32_t k = st.tile_offset[t] + 1; k < st.tile_offset[t + 1]; ++k) {
      const uint32_t a = st.tile_list[k - 1], b = st.tile_list[k];
      ordered &= st.proj[a].depth < st.proj[b].depth || (st.proj[a].depth == st.proj[b].depth && a < b);
    }
  CHECK(ordered, "tile list out of order");
}

static void test_tile_binning() {
  std::printf("[bin] parallel binning matches a serial reference at 1, 2, 3 and 8 threads\n");
  struct Box { int tx0, ty0, tx1, ty1; };
  const int tiles_x = 13, tiles_y = 9;
  std::mt19937 rng(17);
  for (std::size_t n : {0u, 1u, 7u, 1000u, 100003u}) {
    // Boxes of 1 to 4 tiles a side, clipped to the screen; ids in a shuffled
    // order, standing in for the depth order.
    std::vector<Box> boxes(n);
    std::vector<SortItem<uint32_t>> sorted(n);
    for (std::size_t i = 0; i < n; ++i) {
      Box& b = boxes[i];
      b.tx0 = int(rng() % tiles_x);
      b.ty0 = int(rng() % tiles_y);
      b.tx1 = std::min(tiles_x, b.tx0 + 1 + int(rng() % 4));
      b.ty1 = std::min(tiles_y, b.ty0 + 1 + int(rng() % 4));
      sorted[i] = {0, uint32_t(i)};
    }
    std::shuffle(sorted.begin(), sorted.end(), rng);

    std::vector<uint32_t> want_offset{0}, want_list;
    for (int ty = 0; ty < tiles_y; ++ty)
      for (int tx = 0; tx < tiles_x; ++tx) {
        for (const auto& item : sorted) {
          const Box& b = boxes[item.id];
          if (tx >= b.tx0 && tx < b.tx1 && ty >= b.ty0 && ty < b.ty1) want_list.push_back(item.id);
        }
        want_offset.push_back(uint32_t(want_list.size()));
      }

    // Reused across calls on purpose, to catch stale contents.
    std::vector<uint32_t> offset, list, cursor;
    for (unsigned threads : {1u, 2u, 3u, 8u}) {
      ThreadPool pool(threads);
      // min_block 1 forces one block per thread; the default is what render uses.
      for (std::size_t min_block : {std::size_t(1), std::size_t(1) << 14}) {
        bin_tiles(boxes, sorted, tiles_x, tiles_y, pool, offset, list, cursor, min_block);
        CHECK(offset == want_offset && list == want_list, "n=%zu threads=%u min_block=%zu differs from serial", n,
              threads, min_block);
      }
    }
  }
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
  test_radix_sort();
  test_depth_ties();
  test_tile_binning();
  test_gradients_finite_difference();
  if (g_failures) {
    std::printf("\n%d check(s) FAILED\n", g_failures);
    return 1;
  }
  std::printf("\nall tests passed\n");
  return 0;
}
