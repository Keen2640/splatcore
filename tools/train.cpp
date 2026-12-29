// Fits a Gaussian scene to multi-view images from random initialization and
// scores two predictions on held-out cameras the optimizer never sees:
//   * novel-view color  -> PSNR (dB)
//   * per-pixel depth   -> AbsRel and delta<1.05, learned from 2D images only
//
//   ./build/train [--iters 3000] [--n 8000] [--width 256] [--height 192]
//                 [--views 48] [--test-views 8] [--threads 0] [--seed 1]
//                 [--out out] [--prune-alpha 0] [--prune-scale 0]
//                 [--densify-every 0] [--densify-from 500] [--densify-until iters/2]
//                 [--densify-grad 2e-4] [--max-n 100000] [--reset-opacity-every 0]
//
// --densify-every K > 0 clones, splits and prunes every K iterations between
// --densify-from and --densify-until. --reset-opacity-every K lowers all
// opacities every K iterations, also only before --densify-until. Both are off
// by default.
//
// --prune-alpha or --prune-scale prunes the finished model (after every file is
// written) and prints the Gaussian count and held-out scores after pruning.
//
// It also writes the training timeline (all Gaussians at ~24 iterations) and
// a JSON manifest that the web viewer in web/ plays back.
//
// Ground truth is a procedural scene rendered by the same rasterizer
// (no real photos yet: a from-scratch structure-from-motion front end is the
// next milestone, see README).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>

#include "splat/density_control.hpp"
#include "splat/io.hpp"
#include "splat/optim.hpp"
#include "splat/rasterizer.hpp"
#include "splat/synthetic.hpp"

using namespace splat;
using Clock = std::chrono::steady_clock;

struct Args {
  int iters = 3000, n = 8000, width = 256, height = 192, views = 48, test_views = 8, threads = 0;
  uint32_t seed = 1;
  std::string out = "out";
  float prune_alpha = 0, prune_scale = 0;  // 0 = off
  int densify_every = 0, densify_from = 500, densify_until = -1, reset_opacity_every = 0;  // 0 = off
  DensifySettings densify;
};

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    const char* v = argv[i + 1];
    if (k == "--iters") a.iters = std::atoi(v);
    else if (k == "--n") a.n = std::atoi(v);
    else if (k == "--width") a.width = std::atoi(v);
    else if (k == "--height") a.height = std::atoi(v);
    else if (k == "--views") a.views = std::atoi(v);
    else if (k == "--test-views") a.test_views = std::atoi(v);
    else if (k == "--threads") a.threads = std::atoi(v);
    else if (k == "--seed") a.seed = uint32_t(std::atoi(v));
    else if (k == "--out") a.out = v;
    else if (k == "--prune-alpha") a.prune_alpha = float(std::atof(v));
    else if (k == "--prune-scale") a.prune_scale = float(std::atof(v));
    else if (k == "--densify-every") a.densify_every = std::atoi(v);
    else if (k == "--densify-from") a.densify_from = std::atoi(v);
    else if (k == "--densify-until") a.densify_until = std::atoi(v);
    else if (k == "--densify-grad") a.densify.grad_threshold = std::atof(v);
    else if (k == "--max-n") a.densify.max_count = std::size_t(std::atoll(v));
    else if (k == "--reset-opacity-every") a.reset_opacity_every = std::atoi(v);
    else { std::fprintf(stderr, "unknown flag %s\n", k.c_str()); std::exit(2); }
  }
  return a;
}

static void side_by_side(const Image<float>& a, const Image<float>& b, const std::string& path) {
  Image<float> o(a.width * 2, a.height);
  for (int y = 0; y < a.height; ++y)
    for (int x = 0; x < a.width; ++x)
      for (int c = 0; c < 3; ++c) {
        o.data[3 * (y * o.width + x) + c] = a.data[3 * (y * a.width + x) + c];
        o.data[3 * (y * o.width + x + a.width) + c] = b.data[3 * (y * b.width + x) + c];
      }
  write_ppm(path, o);
}

struct ViewScore { double psnr = 0, abs_rel = 0, delta = 0; };

static void write_camera_json(FILE* f, const Camera<float>& c) {
  std::fprintf(f, "{\"R\":[");
  for (int i = 0; i < 9; ++i) std::fprintf(f, "%s%.7g", i ? "," : "", c.R[i / 3][i % 3]);
  std::fprintf(f, "],\"t\":[%.7g,%.7g,%.7g],\"fx\":%.7g,\"fy\":%.7g,\"cx\":%.7g,\"cy\":%.7g,\"w\":%d,\"h\":%d",
               c.t.x, c.t.y, c.t.z, c.fx, c.fy, c.cx, c.cy, c.width, c.height);
}

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  std::filesystem::create_directories(args.out);
  ThreadPool pool(args.threads > 0 ? unsigned(args.threads) : std::thread::hardware_concurrency());
  RasterSettings<float> rs;
  rs.background = {0.02f, 0.02f, 0.05f};

  // Ground truth.
  const Gaussians<float> gt = torus_knot_scene(5000, 3000, 42);
  auto cams = orbit_cameras(args.views + args.test_views, 4.2f, args.width, args.height, 7);
  std::vector<Camera<float>> train_cams, test_cams;
  const int stride = (args.views + args.test_views) / args.test_views;
  for (int i = 0; i < int(cams.size()); ++i)
    ((i % stride == stride / 2 && int(test_cams.size()) < args.test_views) ? test_cams : train_cams)
        .push_back(cams[i]);

  struct Target { Image<float> img; std::vector<float> depth, alpha; };
  auto render_full = [&](const Gaussians<float>& g, const Camera<float>& c) {
    Target t;
    ForwardState<float> st;
    render_forward(g, c, rs, pool, t.img, st);
    render_depth(c, rs, pool, st, t.depth, t.alpha);
    return t;
  };
  std::vector<Image<float>> train_imgs;
  std::vector<Target> test_targets;
  for (auto& c : train_cams) train_imgs.push_back(render_full(gt, c).img);
  for (auto& c : test_cams) test_targets.push_back(render_full(gt, c));
  std::printf("ground truth: %zu Gaussians | %zu train views, %zu held-out views at %dx%d | %u threads\n",
              gt.size(), train_cams.size(), test_cams.size(), args.width, args.height, pool.size());

  // Random initialization in the scene's bounding box: no knowledge of the
  // ground-truth geometry, colors or opacities.
  Gaussians<float> g;
  g.resize(std::size_t(args.n));
  {
    std::mt19937 rng(args.seed);
    std::uniform_real_distribution<float> u(-1, 1);
    std::normal_distribution<float> nrm(0, 1);
    for (int i = 0; i < args.n; ++i) {
      g.mean[3 * i] = 1.9f * u(rng);
      g.mean[3 * i + 1] = 0.1f + 0.7f * u(rng);
      g.mean[3 * i + 2] = 1.9f * u(rng);
      for (int k = 0; k < 3; ++k) g.log_scale[3 * i + k] = std::log(0.05f);
      for (int k = 0; k < 4; ++k) g.quat[4 * i + k] = nrm(rng);
      g.opacity_logit[i] = logit(0.1f);
      for (int k = 0; k < 3; ++k) g.color_logit[3 * i + k] = 0.0f;  // gray
    }
  }

  AdamGroupLR lr;
  const float mean_lr0 = 6e-4f, mean_lr1 = 6e-6f;
  lr.mean = mean_lr0;
  Adam opt(g, lr);

  // Held-out evaluation: color PSNR, and depth on pixels the ground truth
  // covers (accumulated opacity > 0.9).
  auto evaluate = [&](std::vector<ViewScore>* per_view) {
    ViewScore mean;
    for (std::size_t i = 0; i < test_cams.size(); ++i) {
      Target p = render_full(g, test_cams[i]);
      const Target& t = test_targets[i];
      ViewScore s;
      s.psnr = psnr(p.img, t.img);
      double abs_rel = 0, good = 0, count = 0;
      for (std::size_t k = 0; k < t.depth.size(); ++k) {
        if (t.alpha[k] < 0.9f) continue;
        const double dg = t.depth[k], dp = p.depth[k];
        abs_rel += std::fabs(dp - dg) / dg;
        if (dp > 0 && std::max(dp / dg, dg / dp) < 1.05) good += 1;
        count += 1;
      }
      s.abs_rel = abs_rel / count;
      s.delta = good / count;
      if (per_view) per_view->push_back(s);
      mean.psnr += s.psnr / test_cams.size();
      mean.abs_rel += s.abs_rel / test_cams.size();
      mean.delta += s.delta / test_cams.size();
    }
    return mean;
  };

  // Snapshot schedule: dense early (where the structure emerges), sparse late.
  std::vector<int> snap_iters = {0, 5, 10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300,
                                 400, 500, 650, 800, 1000, 1250, 1500, 2000, 2500, 3000};
  while (!snap_iters.empty() && snap_iters.back() > args.iters) snap_iters.pop_back();
  if (snap_iters.back() != args.iters) snap_iters.push_back(args.iters);
  std::size_t next_snap = 0;
  FILE* timeline = std::fopen((args.out + "/timeline.bin").c_str(), "wb");
  struct SnapInfo { int iter; ViewScore score; double l1; std::size_t count; };
  std::vector<SnapInfo> snaps;

  FILE* csv = std::fopen((args.out + "/train_log.csv").c_str(), "w");
  std::fprintf(csv, "iter,train_l1,test_psnr,test_depth_absrel,test_depth_delta105,elapsed_s\n");
  std::printf("%6s %9s %10s %12s %11s %8s\n", "iter", "train L1", "test PSNR", "depth AbsRel", "depth d<1.05",
              "time(s)");

  std::mt19937 rng(args.seed + 1);
  std::uniform_int_distribution<std::size_t> pick(0, train_cams.size() - 1);
  Image<float> img, dimg;
  ForwardState<float> st;
  Gaussians<float> grad;
  double fwd_s = 0, bwd_s = 0, opt_s = 0, l1_window = 0, last_l1 = 0;
  int l1_count = 0;
  // Density control. origin[i] is the index, in the last snapshot written, of
  // the Gaussian that i is or descends from.
  const bool densify = args.densify_every > 0;
  const int densify_until = args.densify_until >= 0 ? args.densify_until : args.iters / 2;
  DensityStats stats;
  stats.reset(g.size());
  std::vector<float> screen_grad;
  std::vector<uint32_t> origin(g.size());
  std::iota(origin.begin(), origin.end(), 0u);
  std::mt19937 split_rng(args.seed + 2);
  DensifyResult changes;
  const auto t0 = Clock::now();
  double eval_s = 0;
  for (int it = 0; it <= args.iters; ++it) {
    if (it > 0) {
      const float frac = float(it) / float(args.iters);
      opt.set_mean_lr(mean_lr0 * std::pow(mean_lr1 / mean_lr0, frac));  // log-linear decay
      const std::size_t v = pick(rng);
      auto a = Clock::now();
      render_forward(g, train_cams[v], rs, pool, img, st);
      auto b = Clock::now();
      last_l1 = l1_loss(img, train_imgs[v], &dimg);
      l1_window += last_l1;
      ++l1_count;
      render_backward(g, train_cams[v], rs, pool, st, dimg, grad, densify ? &screen_grad : nullptr);
      auto c = Clock::now();
      opt.step(g, grad);
      if (densify && it <= densify_until) {
        stats.add(st, screen_grad, args.width, args.height);
        if (it >= args.densify_from && it % args.densify_every == 0) {
          const DensifyResult r = densify_and_prune(g, opt, stats, origin, split_rng, args.densify);
          changes.cloned += r.cloned;
          changes.split += r.split;
          changes.pruned += r.pruned;
        }
      }
      // Not on the last densification iteration, so there is time to recover.
      if (args.reset_opacity_every > 0 && it < densify_until && it % args.reset_opacity_every == 0)
        reset_opacity(g, opt);
      auto d = Clock::now();
      fwd_s += std::chrono::duration<double>(b - a).count();
      bwd_s += std::chrono::duration<double>(c - b).count();
      opt_s += std::chrono::duration<double>(d - c).count();
    }
    const bool snap = next_snap < snap_iters.size() && it == snap_iters[next_snap];
    if (snap || it % 250 == 0) {
      const auto e0 = Clock::now();
      const ViewScore s = evaluate(nullptr);
      eval_s += std::chrono::duration<double>(Clock::now() - e0).count();
      const double el = std::chrono::duration<double>(Clock::now() - t0).count() - eval_s;
      const double l1 = l1_count ? l1_window / l1_count : 0.0;
      if (it % 250 == 0) {
        std::printf("%6d %9.4f %10.2f %12.4f %11.3f %8.2f\n", it, l1, s.psnr, s.abs_rel, s.delta, el);
        std::fprintf(csv, "%d,%.5f,%.4f,%.5f,%.4f,%.3f\n", it, l1, s.psnr, s.abs_rel, s.delta, el);
        l1_window = 0;
        l1_count = 0;
      }
      if (snap) {
        append_snapshot(timeline, g);
        if (densify && !snaps.empty()) append_sources(timeline, origin);
        origin.resize(g.size());
        std::iota(origin.begin(), origin.end(), 0u);
        snaps.push_back({it, s, it ? last_l1 : 0.0, g.size()});
        ++next_snap;
      }
    }
  }
  std::fclose(csv);
  std::fclose(timeline);
  const double total = fwd_s + bwd_s + opt_s;
  std::printf("\nper iteration: forward %.2f ms | backward %.2f ms | adam %.2f ms | total %.2f ms\n",
              1e3 * fwd_s / args.iters, 1e3 * bwd_s / args.iters, 1e3 * opt_s / args.iters,
              1e3 * total / args.iters);

  if (densify || args.reset_opacity_every > 0)
    std::printf("density control: %d -> %zu Gaussians | cloned %zu, split %zu, pruned %zu\n", args.n, g.size(),
                changes.cloned, changes.split, changes.pruned);

  std::vector<ViewScore> per_view;
  const ViewScore final_score = evaluate(&per_view);
  std::printf("held-out views (never trained on):\n");
  for (std::size_t i = 0; i < per_view.size(); ++i)
    std::printf("  view %zu: PSNR %.2f dB | depth AbsRel %.4f | depth d<1.05 %.3f\n", i, per_view[i].psnr,
                per_view[i].abs_rel, per_view[i].delta);
  std::printf("  mean  : PSNR %.2f dB | depth AbsRel %.4f | depth d<1.05 %.3f\n", final_score.psnr,
              final_score.abs_rel, final_score.delta);

  for (std::size_t i = 0; i < std::min<std::size_t>(3, test_cams.size()); ++i)
    side_by_side(test_targets[i].img, render_full(g, test_cams[i]).img,
                 args.out + "/test_view_" + std::to_string(i) + ".ppm");
  write_splat(args.out + "/trained.splat", g);
  write_splat(args.out + "/ground_truth.splat", gt);
  {
    FILE* f = std::fopen((args.out + "/ground_truth.bin").c_str(), "wb");
    append_snapshot(f, gt);
    std::fclose(f);
  }

  // Manifest for the web viewer.
  FILE* m = std::fopen((args.out + "/manifest.json").c_str(), "w");
  std::fprintf(m, "{\n\"format\":{\"record_bytes\":%d,\"pos_range\":%g,\"log_scale_range\":%g},\n",
               kSnapshotRecordBytes, kPosRange, kLogScaleRange);
  std::fprintf(m, "\"num_gaussians\":%zu,\"num_gt_gaussians\":%zu,\n", g.size(), gt.size());
  std::fprintf(m, "\"background\":[%g,%g,%g],\"low_pass\":%g,\n", rs.background.x, rs.background.y,
               rs.background.z, rs.low_pass);
  std::fprintf(m, "\"train\":{\"iters\":%d,\"views\":%zu,\"width\":%d,\"height\":%d,\"threads\":%u,"
                  "\"ms_per_iter\":%.3f,\"forward_ms\":%.3f,\"backward_ms\":%.3f},\n",
               args.iters, train_cams.size(), args.width, args.height, pool.size(), 1e3 * total / args.iters,
               1e3 * fwd_s / args.iters, 1e3 * bwd_s / args.iters);
  std::fprintf(m, "\"final\":{\"psnr\":%.4f,\"depth_absrel\":%.5f,\"depth_delta105\":%.4f},\n",
               final_score.psnr, final_score.abs_rel, final_score.delta);
  std::fprintf(m, "\"snapshots\":[\n");
  for (std::size_t i = 0; i < snaps.size(); ++i) {
    std::fprintf(m, "  {\"iter\":%d,\"psnr\":%.4f,\"depth_absrel\":%.5f,\"depth_delta105\":%.4f", snaps[i].iter,
                 snaps[i].score.psnr, snaps[i].score.abs_rel, snaps[i].score.delta);
    if (densify) std::fprintf(m, ",\"count\":%zu", snaps[i].count);
    std::fprintf(m, "}%s\n", i + 1 < snaps.size() ? "," : "");
  }
  std::fprintf(m, "],\n\"train_cameras\":[\n");
  for (std::size_t i = 0; i < train_cams.size(); ++i) {
    std::fprintf(m, "  ");
    write_camera_json(m, train_cams[i]);
    std::fprintf(m, "}%s\n", i + 1 < train_cams.size() ? "," : "");
  }
  std::fprintf(m, "],\n\"test_cameras\":[\n");
  for (std::size_t i = 0; i < test_cams.size(); ++i) {
    std::fprintf(m, "  ");
    write_camera_json(m, test_cams[i]);
    std::fprintf(m, ",\"psnr\":%.4f,\"depth_absrel\":%.5f,\"depth_delta105\":%.4f}%s\n", per_view[i].psnr,
                 per_view[i].abs_rel, per_view[i].delta, i + 1 < test_cams.size() ? "," : "");
  }
  std::fprintf(m, "]\n}\n");
  std::fclose(m);
  std::printf("wrote %s/{manifest.json, timeline.bin, ground_truth.bin, trained.splat, test_view_*.ppm, "
              "train_log.csv}\n", args.out.c_str());

  if (args.prune_alpha > 0 || args.prune_scale > 0) {
    // Median over 9 passes of the mean forward time per held-out view.
    auto forward_ms = [&] {
      std::vector<double> ms;
      for (int r = 0; r < 9; ++r) {
        const auto a = Clock::now();
        for (auto& c : test_cams) render_forward(g, c, rs, pool, img, st);
        ms.push_back(1e3 * std::chrono::duration<double>(Clock::now() - a).count() / test_cams.size());
      }
      std::sort(ms.begin(), ms.end());
      return ms[ms.size() / 2];
    };
    const double ms_before = forward_ms();
    std::vector<Image<float>> before;
    for (auto& c : test_cams) before.push_back(render_full(g, c).img);
    const auto keep = prune_keep(g, PruneSettings<float>{args.prune_alpha, args.prune_scale});
    const std::size_t n_before = g.size();
    compact(g, keep);
    opt.compact(keep);
    std::size_t changed = 0;
    for (std::size_t i = 0; i < test_cams.size(); ++i) changed += render_full(g, test_cams[i]).img.data != before[i].data;
    const ViewScore s = evaluate(nullptr);
    std::printf("prune (min opacity %g, max scale %g): %zu -> %zu Gaussians | held-out PSNR %.3f -> %.3f dB | "
                "depth AbsRel %.5f -> %.5f | %zu of %zu held-out images changed | forward %.2f -> %.2f ms\n",
                args.prune_alpha, args.prune_scale, n_before, g.size(), final_score.psnr, s.psnr,
                final_score.abs_rel, s.abs_rel, changed, test_cams.size(),
                ms_before, forward_ms());
  }
  return 0;
}
