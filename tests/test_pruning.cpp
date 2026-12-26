// Pruning tests: which Gaussians are selected, that removing invisible ones
// leaves images bit-identical, and that survivors keep their own Adam state.
#include <cstdio>
#include <random>

#include "splat/optim.hpp"
#include "splat/prune.hpp"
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

// True if Gaussian j of `small` equals Gaussian keep[j] of `full` in every group.
template <class T>
static bool survivors_match(const Gaussians<T>& small, const Gaussians<T>& full, const std::vector<uint32_t>& keep) {
  if (small.size() != keep.size()) return false;
  const auto a = small.groups(), b = full.groups();
  for (int k = 0; k < 5; ++k) {
    const std::size_t stride = b[k]->size() / full.size();
    if (a[k]->size() != keep.size() * stride) return false;
    for (std::size_t j = 0; j < keep.size(); ++j)
      for (std::size_t c = 0; c < stride; ++c)
        if ((*a[k])[j * stride + c] != (*b[k])[keep[j] * stride + c]) return false;
  }
  return true;
}

static void test_selection() {
  std::printf("[prune] opacity and scale thresholds\n");
  Gaussians<double> g;
  g.resize(5);
  const double min_op = PruneSettings<double>{}.min_opacity;
  CHECK(min_op == RasterSettings<double>{}.min_alpha, "default differs from the renderer's cutoff");
  g.opacity_logit = {logit(0.5), logit(0.5 * min_op), logit(1.01 * min_op), logit(0.99 * min_op), logit(0.9)};
  for (auto& s : g.log_scale) s = std::log(0.1);
  g.log_scale[3 * 4 + 1] = std::log(2.0);  // one long axis on the last one
  CHECK((prune_keep(g) == std::vector<uint32_t>{0, 2, 4}), "opacity test");
  CHECK((prune_keep(g, PruneSettings<double>{min_op, 1.0}) == std::vector<uint32_t>{0, 2}), "scale test");
}

template <class T> static void test_invisible_removal_is_exact(const char* type) {
  std::printf("[prune] removing Gaussians below min_alpha leaves the image bit-identical (%s)\n", type);
  Gaussians<T> g = random_gaussians<T>(2000, T(1), T(0.06), 17);
  const T min_alpha = RasterSettings<T>{}.min_alpha;
  std::size_t faint = 0;
  for (std::size_t i = 0; i < g.size(); i += 3, ++faint)  // every third one, some just under the cutoff
    g.opacity_logit[i] = logit(min_alpha * (i % 2 ? T(0.999) : T(0.1)));
  const auto cam = Camera<float>::look_at({0, -1, -3.5f}, {0, 0, 0}, {0, -1, 0}, 0.9f, 160, 120).cast<T>();
  ThreadPool pool(4);
  Image<T> before, after;
  ForwardState<T> st;
  render_forward(g, cam, RasterSettings<T>{}, pool, before, st);
  const std::size_t visible_before = st.num_visible;

  const Gaussians<T> full = g;
  const auto keep = prune_keep(g);
  compact(g, keep);
  CHECK(keep.size() == full.size() - faint, "kept %zu of %zu, expected to drop %zu", keep.size(), full.size(), faint);
  CHECK(survivors_match(g, full, keep), "parameters moved to the wrong Gaussian");
  render_forward(g, cam, RasterSettings<T>{}, pool, after, st);
  CHECK(st.num_visible < visible_before, "nothing visible was removed, so the test is vacuous");
  CHECK(before.data == after.data, "image changed");

  // Control: a cutoff above the renderer's removes visible Gaussians.
  compact(g, prune_keep(g, PruneSettings<T>{T(0.5), T(0)}));
  render_forward(g, cam, RasterSettings<T>{}, pool, after, st);
  CHECK(before.data != after.data, "removing visible Gaussians did not change the image");
}

static void test_adam_keeps_own_moments() {
  std::printf("[prune] survivors keep their own Adam moments and next step\n");
  Gaussians<float> g = random_gaussians<float>(200, 1.0f, 0.06f, 5);
  Gaussians<float> grad;
  grad.resize(g.size());
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> u(-1, 1);
  auto randomize = [&] {
    for (auto* v : grad.groups())
      for (auto& x : *v) x = u(rng);
  };
  Adam opt(g);
  for (int it = 0; it < 3; ++it) {
    randomize();
    opt.step(g, grad);
  }

  std::vector<uint32_t> keep;
  for (uint32_t i = 0; i < g.size(); ++i)
    if (i % 3 != 0 && i < 190) keep.push_back(i);  // gaps at the start, a cut at the end
  Gaussians<float> pg = g, pgrad;
  Adam popt = opt;
  compact(pg, keep);
  popt.compact(keep);
  CHECK(survivors_match(popt.first_moment(), opt.first_moment(), keep), "first moments");
  CHECK(survivors_match(popt.second_moment(), opt.second_moment(), keep), "second moments");

  // One more step in both: survivors must land on exactly the same parameters,
  // which also checks that the bias-correction step count was not reset.
  randomize();
  pgrad = grad;
  compact(pgrad, keep);
  opt.step(g, grad);
  popt.step(pg, pgrad);
  CHECK(survivors_match(pg, g, keep), "parameters differ after the next step");

  compact(pg, {});
  popt.compact({});
  CHECK(pg.size() == 0 && pg.mean.empty() && popt.first_moment().quat.empty(), "keeping none");
}

int main() {
  test_selection();
  test_invisible_removal_is_exact<float>("float");
  test_invisible_removal_is_exact<double>("double");
  test_adam_keeps_own_moments();
  if (g_failures) {
    std::printf("\n%d check(s) FAILED\n", g_failures);
    return 1;
  }
  std::printf("\nall tests passed\n");
  return 0;
}
