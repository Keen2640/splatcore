// Density control during training: one step that clones, splits and prunes the
// parameters and both Adam moments together, and the periodic opacity reset.
#pragma once
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "optim.hpp"

namespace splat {

struct DensifySettings {
  double grad_threshold = 2e-4;  // for both cloning and splitting
  float min_opacity = 0.005f;    // prune below this (the 3DGS paper's value)
  std::size_t max_count = 100000;  // no growth beyond this
};

struct DensifyResult { std::size_t cloned = 0, split = 0, pruned = 0; };

// Both sets are selected before any array changes, so they refer to the same
// Gaussians as `stats`. `origin` holds one id per Gaussian that new ones
// inherit from their parent; the trainer uses it to tell the viewer where each
// Gaussian came from. `stats` is reset to the new count.
inline DensifyResult densify_and_prune(Gaussians<float>& g, Adam& opt, DensityStats& stats,
                                       std::vector<uint32_t>& origin, std::mt19937& rng,
                                       const DensifySettings& s = {}) {
  auto clones = clone_select(g, stats, CloneSettings<float>{s.grad_threshold});
  auto splits = split_select(g, stats, SplitSettings<float>{s.grad_threshold});
  // A clone and a split each add one Gaussian net. Over the cap, lower ids win.
  const std::size_t room = s.max_count > g.size() ? s.max_count - g.size() : 0;
  clones.resize(std::min(clones.size(), room));
  splits.resize(std::min(splits.size(), room - clones.size()));

  append_copies(g, clones);
  opt.extend(clones.size());
  for (uint32_t id : clones) origin.push_back(origin[id]);

  // Ids of the split parents are unchanged by appending the clones.
  auto keep = append_children(g, splits, rng);
  opt.extend(2 * splits.size());
  for (int copy = 0; copy < 2; ++copy)
    for (uint32_t id : splits) origin.push_back(origin[id]);
  auto apply = [&](const std::vector<uint32_t>& k) {
    compact(g, k);
    opt.compact(k);
    for (std::size_t j = 0; j < k.size(); ++j) origin[j] = origin[k[j]];
    origin.resize(k.size());
  };
  apply(keep);  // removes the split parents

  const auto visible = prune_keep(g, PruneSettings<float>{s.min_opacity});
  const std::size_t pruned = g.size() - visible.size();
  apply(visible);
  stats.reset(g.size());
  return {clones.size(), splits.size(), pruned};
}

// Lowers every opacity to at most `max_opacity` and clears the opacity moments.
// Gaussians the images need regain opacity; the rest stay faint and are pruned.
inline void reset_opacity(Gaussians<float>& g, Adam& opt, float max_opacity = 0.01f) {
  const float cap = std::log(max_opacity / (1 - max_opacity));
  for (float& o : g.opacity_logit) o = std::min(o, cap);
  std::fill(opt.first_moment().opacity_logit.begin(), opt.first_moment().opacity_logit.end(), 0.0f);
  std::fill(opt.second_moment().opacity_logit.begin(), opt.second_moment().opacity_logit.end(), 0.0f);
}

}  // namespace splat
