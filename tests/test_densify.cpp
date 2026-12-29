// Densification tests: the screen-space gradient behind the statistic, which
// Gaussians get cloned or split, where split children land, and what the new
// Gaussians and their optimizer state hold.
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>

#include "splat/densify.hpp"
#include "splat/density_control.hpp"
#include "splat/optim.hpp"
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

// sum(w * image), composited directly from projected values so that a test can
// move one Gaussian on screen and leave its shape and depth alone.
static double composite_loss(const ForwardState<double>& st, const Camera<double>& cam,
                             const RasterSettings<double>& rs, const std::vector<double>& w) {
  std::vector<uint32_t> order(st.proj.size());
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(),
                   [&](uint32_t a, uint32_t b) { return st.proj[a].depth < st.proj[b].depth; });
  double loss = 0;
  for (int py = 0; py < cam.height; ++py)
    for (int px = 0; px < cam.width; ++px) {
      double Tr = 1, c[3] = {0, 0, 0};
      for (uint32_t id : order) {
        const auto& p = st.proj[id];
        const int tx = px / kTile, ty = py / kTile;
        if (!p.valid || tx < p.tx0 || tx >= p.tx1 || ty < p.ty0 || ty >= p.ty1) continue;
        const double dx = px + 0.5 - p.u, dy = py + 0.5 - p.v;
        const double power = -0.5 * (p.conic_a * dx * dx + p.conic_c * dy * dy) - p.conic_b * dx * dy;
        if (power > 0) continue;
        const double alpha = std::min(rs.max_alpha, p.opacity * std::exp(power));
        if (alpha < rs.min_alpha) continue;
        if (Tr * (1 - alpha) < rs.min_transmittance) break;
        for (int k = 0; k < 3; ++k) c[k] += alpha * Tr * p.rgb[k];
        Tr *= 1 - alpha;
      }
      const double bg[3] = {rs.background.x, rs.background.y, rs.background.z};
      for (int k = 0; k < 3; ++k) loss += w[3 * (std::size_t(py) * cam.width + px) + k] * (c[k] + Tr * bg[k]);
    }
  return loss;
}

static void test_screen_gradient_finite_difference() {
  std::printf("[clone] screen-space position gradient vs central finite differences (double)\n");
  // One thread: with more, backward sums per-thread buffers in scheduling order,
  // and the exact comparison below would see rounding differences.
  ThreadPool pool(1);
  Gaussians<double> g = random_gaussians<double>(24, 0.6, 0.12, 3);
  for (std::size_t i = 0; i < g.size(); ++i) g.mean[3 * i + 2] += 3.0;
  g.mean[2] = -1;  // one behind the camera, which must report zero
  const auto cam = Camera<float>::look_at({0.3f, -0.2f, 0}, {0, 0, 3}, {0, -1, 0}, 0.8f, 48, 40).cast<double>();
  RasterSettings<double> rs;
  rs.background = {0.2, 0.4, 0.6};
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-1, 1);
  Image<double> img, dimg(cam.width, cam.height);
  for (auto& x : dimg.data) x = u(rng);
  ForwardState<double> st;
  render_forward(g, cam, rs, pool, img, st);

  double direct = 0;
  for (std::size_t i = 0; i < img.data.size(); ++i) direct += dimg.data[i] * img.data[i];
  CHECK(std::fabs(composite_loss(st, cam, rs, dimg.data) - direct) < 1e-9, "reference compositor disagrees");

  Gaussians<double> grad, plain;
  std::vector<double> screen;
  render_backward(g, cam, rs, pool, st, dimg, grad, &screen);
  render_backward(g, cam, rs, pool, st, dimg, plain);
  CHECK(screen.size() == 2 * g.size(), "size %zu", screen.size());
  CHECK(grad.mean == plain.mean, "asking for screen gradients changed the parameter gradients");
  CHECK(screen[0] == 0 && screen[1] == 0, "culled Gaussian has a gradient");

  const double eps = 1e-6;
  double num2 = 0, diff2 = 0;
  for (std::size_t i = 0; i < g.size(); ++i)
    for (int axis = 0; axis < 2; ++axis) {
      double& x = axis ? st.proj[i].v : st.proj[i].u;
      const double old = x;
      x = old + eps;
      const double lp = composite_loss(st, cam, rs, dimg.data);
      x = old - eps;
      const double lm = composite_loss(st, cam, rs, dimg.data);
      x = old;
      const double fd = (lp - lm) / (2 * eps);
      num2 += fd * fd;
      diff2 += (fd - screen[2 * i + axis]) * (fd - screen[2 * i + axis]);
    }
  const double rel = std::sqrt(diff2 / std::max(num2, 1e-30));
  std::printf("  params=%zu  relative L2 error=%.2e\n", screen.size(), rel);
  CHECK(num2 > 1e-6, "gradients are all near zero, so the test is vacuous");
  CHECK(rel < 1e-5, "screen gradient relative error %.3e", rel);
}

static void test_statistic() {
  std::printf("[clone] statistic: mean gradient length in NDC over the views that saw it\n");
  ForwardState<double> st;
  st.proj.resize(2);
  st.proj[0].valid = true;
  DensityStats s;
  s.reset(2);
  s.add(st, std::vector<double>{3, 4, 7, 7}, 2, 2);  // half extents of 1: length 5
  s.add(st, std::vector<double>{1, 0, 7, 7}, 6, 8);  // length 3
  st.proj[0].valid = false;
  s.add(st, std::vector<double>{100, 100, 7, 7}, 2, 2);  // not visible: ignored
  CHECK(s.views[0] == 2 && s.mean(0) == 4.0, "mean %g over %u views", s.mean(0), s.views[0]);
  CHECK(s.views[1] == 0 && s.mean(1) == 0.0, "never-visible Gaussian");
}

static void test_selection() {
  std::printf("[clone] only small Gaussians at or above the gradient threshold\n");
  Gaussians<double> g;
  g.resize(5);
  for (auto& s : g.log_scale) s = std::log(0.01);
  g.log_scale[3 * 2 + 1] = std::log(0.5);  // large on one axis: a split candidate
  DensityStats stats;
  stats.reset(5);
  stats.sum = {2.0, 1.9, 9.0, 0.0, 6.0};
  stats.views = {2, 2, 1, 0, 2};
  const CloneSettings<double> s{1.0, 0.02};
  CHECK((clone_select(g, stats, s) == std::vector<uint32_t>{0, 4}), "selection");
}

static void test_copies_and_adam_state() {
  std::printf("[clone] clones copy parameters and start with zero moments\n");
  Gaussians<float> g = random_gaussians<float>(50, 1.0f, 0.06f, 5);
  Gaussians<float> grad;
  grad.resize(g.size());
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> u(-1, 1);
  for (auto* v : grad.groups())
    for (auto& x : *v) x = u(rng);
  Adam opt(g);
  for (int it = 0; it < 3; ++it) opt.step(g, grad);

  const std::vector<uint32_t> ids{0, 7, 49};
  Gaussians<float> big = g;
  Adam bopt = opt;
  append_copies(big, ids);
  bopt.extend(ids.size());

  CHECK(big.size() == g.size() + ids.size(), "size %zu", big.size());
  const auto check_group = [&](const std::vector<float>& after, const std::vector<float>& before, bool zeros) {
    const std::size_t stride = before.size() / g.size();
    CHECK(after.size() == before.size() + ids.size() * stride, "group size");
    CHECK(std::equal(before.begin(), before.end(), after.begin()), "an existing entry changed");
    for (std::size_t j = 0; j < ids.size(); ++j)
      for (std::size_t c = 0; c < stride; ++c)
        CHECK(after[before.size() + j * stride + c] == (zeros ? 0.0f : before[ids[j] * stride + c]), "new entry");
  };
  for (int k = 0; k < 5; ++k) {
    check_group(*big.groups()[k], *g.groups()[k], false);
    check_group(*bopt.first_moment().groups()[k], *opt.first_moment().groups()[k], true);
    check_group(*bopt.second_moment().groups()[k], *opt.second_moment().groups()[k], true);
  }

  // The originals step exactly as they would have without cloning.
  Gaussians<float> bgrad = grad;
  append_copies(bgrad, ids);
  opt.step(g, grad);
  bopt.step(big, bgrad);
  CHECK(std::equal(g.mean.begin(), g.mean.end(), big.mean.begin()), "originals diverged");
}

// Two copies composite as 1 - (1 - a)^2, so cloning is not image-preserving.
static void test_clone_raises_opacity() {
  std::printf("[clone] a cloned Gaussian covers more than the original\n");
  ThreadPool pool(2);
  Gaussians<double> g;
  g.resize(1);
  g.mean = {0, 0, 4};
  g.log_scale = {std::log(0.1), std::log(0.1), std::log(0.1)};
  g.quat = {1, 0, 0, 0};
  g.opacity_logit = {logit(0.6)};
  g.color_logit = {logit(0.9), logit(0.9), logit(0.9)};
  Camera<double> cam;
  cam.fx = cam.fy = 32;
  cam.cx = cam.cy = 16.5;  // center of pixel 16
  cam.width = cam.height = 32;
  Image<double> img;
  ForwardState<double> st;
  const std::size_t c = 3 * (16 * 32 + 16);
  render_forward(g, cam, RasterSettings<double>{}, pool, img, st);
  const double one = img.data[c];
  append_copies(g, {0});
  render_forward(g, cam, RasterSettings<double>{}, pool, img, st);
  CHECK(std::fabs(one - 0.6 * 0.9) < 1e-12, "single %g", one);
  CHECK(std::fabs(img.data[c] - (1 - 0.4 * 0.4) * 0.9) < 1e-12, "cloned %g", img.data[c]);
}

static void test_split_selection() {
  std::printf("[split] large high-gradient Gaussians, never the ones cloning takes\n");
  Gaussians<double> g;
  g.resize(5);
  for (auto& s : g.log_scale) s = std::log(0.01);
  g.log_scale[3 * 1 + 2] = std::log(0.5);
  g.log_scale[3 * 2 + 1] = std::log(0.5);
  g.log_scale[3 * 3 + 0] = std::log(0.5);
  DensityStats stats;
  stats.reset(5);
  stats.sum = {2.0, 2.0, 0.9, 0.0, 2.0};
  stats.views = {1, 1, 1, 0, 1};
  CHECK((split_select(g, stats, {1.0, 0.02, 1.6}) == std::vector<uint32_t>{1}), "split selection");
  CHECK((clone_select(g, stats, {1.0, 0.02}) == std::vector<uint32_t>{0, 4}), "clone selection");
}

// Split 20,000 identical parents and compare the 40,000 child offsets with the
// parent's mean and covariance. The standard error of a covariance entry is at
// most sqrt(2 / 40000) = 0.7% of the largest variance; the bound is 3%.
static void test_split_children_follow_parent() {
  std::printf("[split] child means follow the parent's covariance\n");
  const std::size_t n = 20000;
  const Vec3<double> mu{0.3, -0.2, 2.0}, scale{0.4, 0.15, 0.05};
  const Vec4<double> q{1.8, 0.6, -0.8, 0.4};  // deliberately not unit length
  Gaussians<double> g;
  g.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      g.mean[3 * i + k] = mu[k];
      g.log_scale[3 * i + k] = std::log(scale[k]);
    }
    g.quat[4 * i] = q.w; g.quat[4 * i + 1] = q.x; g.quat[4 * i + 2] = q.y; g.quat[4 * i + 3] = q.z;
  }
  std::vector<uint32_t> ids(n);
  std::iota(ids.begin(), ids.end(), 0u);
  std::mt19937 rng(11);
  const auto keep = append_children(g, ids, rng);
  compact(g, keep);
  CHECK(g.size() == 2 * n, "size %zu", g.size());

  const double norm = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  const Mat3<double> R = quat_to_mat(Vec4<double>{q.w / norm, q.x / norm, q.y / norm, q.z / norm});
  Mat3<double> M;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) M[r][c] = R[r][c] * scale[c];
  const Mat3<double> expected = M * transpose(M);

  double mean[3] = {0, 0, 0};
  Mat3<double> cov;
  for (std::size_t i = 0; i < g.size(); ++i) {
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = g.mean[3 * i + k] - mu[k];
    for (int r = 0; r < 3; ++r) {
      mean[r] += d[r] / double(g.size());
      for (int c = 0; c < 3; ++c) cov[r][c] += d[r] * d[c] / double(g.size());
    }
  }
  double worst_mean = 0, worst_cov = 0;
  for (int r = 0; r < 3; ++r) {
    worst_mean = std::max(worst_mean, std::fabs(mean[r]) / scale.x);
    for (int c = 0; c < 3; ++c)
      worst_cov = std::max(worst_cov, std::fabs(cov[r][c] - expected[r][c]) / (scale.x * scale.x));
  }
  std::printf("  mean offset=%.4f of the longest axis, covariance error=%.4f of its square\n", worst_mean, worst_cov);
  CHECK(worst_mean < 0.02, "mean offset %g", worst_mean);
  CHECK(worst_cov < 0.03, "covariance error %g", worst_cov);
}

static void test_split_replaces_parent_and_adam_state() {
  std::printf("[split] parents are replaced by smaller children with zero moments\n");
  Gaussians<float> g = random_gaussians<float>(50, 1.0f, 0.06f, 5);
  Gaussians<float> grad;
  grad.resize(g.size());
  for (auto* v : grad.groups())
    for (auto& x : *v) x = 0.5f;
  Adam opt(g);
  opt.step(g, grad);
  const Gaussians<float> before = g;
  const Gaussians<float> m = opt.first_moment(), v = opt.second_moment();

  const std::vector<uint32_t> ids{0, 7, 49};
  std::mt19937 rng(3);
  const auto keep = append_children(g, ids, rng);
  opt.extend(2 * ids.size());
  compact(g, keep);
  opt.compact(keep);
  CHECK(g.size() == 53, "size %zu", g.size());

  // New layout: the 47 survivors in order, then both sets of 3 children.
  std::vector<uint32_t> source;
  for (uint32_t i = 0; i < 50; ++i)
    if (i != 0 && i != 7 && i != 49) source.push_back(i);
  const std::size_t survivors = source.size();
  for (int copy = 0; copy < 2; ++copy) source.insert(source.end(), ids.begin(), ids.end());

  for (int k = 0; k < 5; ++k) {
    const std::size_t stride = before.groups()[k]->size() / before.size();
    for (std::size_t j = 0; j < g.size(); ++j)
      for (std::size_t c = 0; c < stride; ++c) {
        const std::size_t at = j * stride + c, from = source[j] * stride + c;
        const bool child = j >= survivors;
        const float value = (*g.groups()[k])[at];
        float want = (*before.groups()[k])[from];
        if (child && k == 1) want -= std::log(1.6f);
        if (child && k == 0) CHECK(value != want, "child was not moved");
        else CHECK(std::fabs(value - want) < 1e-6f, "group %d entry %zu", k, at);
        CHECK((*opt.first_moment().groups()[k])[at] == (child ? 0.0f : (*m.groups()[k])[from]), "first moment");
        CHECK((*opt.second_moment().groups()[k])[at] == (child ? 0.0f : (*v.groups()[k])[from]), "second moment");
      }
  }
}

static void test_densify_and_prune_keeps_arrays_aligned() {
  std::printf("[density control] clone, split and prune together keep parameters, moments and origins aligned\n");
  Gaussians<float> g = random_gaussians<float>(6, 1.0f, 0.06f, 9);
  // 0: clone (small), 1: split (large), 2: prune (faint), 3: faint and small with
  // a high gradient, so cloned and then pruned twice. 4 and 5 are left alone.
  const float size[6] = {0.01f, 0.05f, 0.01f, 0.01f, 0.05f, 0.01f};
  for (int i = 0; i < 6; ++i) {
    for (int k = 0; k < 3; ++k) g.log_scale[3 * i + k] = std::log(size[i]);
    g.opacity_logit[i] = logit(i == 2 || i == 3 ? 0.001f : 0.5f);
  }
  Adam opt(g);
  for (std::size_t i = 0; i < g.size(); ++i) opt.first_moment().opacity_logit[i] = float(i + 1);
  const Gaussians<float> before = g;
  DensityStats stats;
  stats.reset(6);
  for (int i : {0, 1, 3}) stats.sum[i] = 1.0;
  stats.views.assign(6, 1);
  std::vector<uint32_t> origin{0, 1, 2, 3, 4, 5};
  std::mt19937 rng(1);
  const DensifyResult r = densify_and_prune(g, opt, stats, origin, rng);
  CHECK(r.cloned == 2 && r.split == 1 && r.pruned == 3, "cloned %zu split %zu pruned %zu", r.cloned, r.split, r.pruned);

  // Survivors 0, 4, 5, then the clone of 0, then the two children of 1.
  const std::vector<uint32_t> want{0, 4, 5, 0, 1, 1};
  CHECK(origin == want, "origin ids");
  CHECK(g.size() == 6 && stats.sum.size() == 6 && stats.views[0] == 0, "sizes and reset statistics");
  const std::vector<float> moment{1, 5, 6, 0, 0, 0};
  CHECK(opt.first_moment().opacity_logit == moment, "moments follow their Gaussians");
  for (std::size_t j = 0; j < g.size() && j < want.size(); ++j)
    CHECK(g.color_logit[3 * j] == before.color_logit[3 * want[j]], "color of %zu", j);

  // At the cap nothing is added, though pruning still runs.
  g = before;
  Adam capped(g);
  stats.reset(6);
  for (int i : {0, 1}) stats.sum[i] = 1.0;
  stats.views.assign(6, 1);
  origin = {0, 1, 2, 3, 4, 5};
  DensifySettings s;
  s.max_count = 7;
  const DensifyResult c = densify_and_prune(g, capped, stats, origin, rng, s);
  CHECK(c.cloned == 1 && c.split == 0 && g.size() == 5, "cap: cloned %zu split %zu size %zu", c.cloned, c.split, g.size());
}

static void test_reset_opacity() {
  std::printf("[density control] opacity reset lowers opacities and clears only their moments\n");
  Gaussians<float> g = random_gaussians<float>(5, 1.0f, 0.06f, 4);
  g.opacity_logit[0] = logit(0.001f);
  g.opacity_logit[1] = logit(0.8f);
  Adam opt(g);
  opt.first_moment().opacity_logit.assign(5, 1.0f);
  opt.second_moment().opacity_logit.assign(5, 1.0f);
  opt.first_moment().mean[0] = 2.0f;
  reset_opacity(g, opt);
  CHECK(g.opacity_logit[0] == logit(0.001f), "a fainter Gaussian is unchanged");
  CHECK(std::fabs(sigmoid(g.opacity_logit[1]) - 0.01f) < 1e-6f, "capped at 0.01");
  CHECK(opt.first_moment().opacity_logit[1] == 0 && opt.second_moment().opacity_logit[1] == 0, "opacity moments");
  CHECK(opt.first_moment().mean[0] == 2.0f, "other moments kept");
}

int main() {
  test_screen_gradient_finite_difference();
  test_statistic();
  test_selection();
  test_copies_and_adam_state();
  test_clone_raises_opacity();
  test_split_selection();
  test_split_children_follow_parent();
  test_split_replaces_parent_and_adam_state();
  test_densify_and_prune_keeps_arrays_aligned();
  test_reset_opacity();
  if (g_failures) {
    std::printf("\n%d check(s) FAILED\n", g_failures);
    return 1;
  }
  std::printf("\nall tests passed\n");
  return 0;
}
