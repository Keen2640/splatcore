// Pruning: drop Gaussians that are nearly transparent or too large, and
// compact the arrays that hold one entry per Gaussian.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "scene.hpp"

namespace splat {

template <class T> struct PruneSettings {
  // Remove opacity below this. The default is RasterSettings::min_alpha: a
  // pixel gets alpha = opacity * exp(power) with power <= 0, so such a
  // Gaussian is skipped at every pixel and removing it cannot change an image.
  T min_opacity = T(1) / T(255);
  // Remove if the longest axis, in world units, exceeds this; 0 turns the test
  // off. Unlike the opacity test this removes visible Gaussians.
  T max_scale = T(0);
};

// Ids of the Gaussians that survive, in increasing order.
template <class T>
std::vector<uint32_t> prune_keep(const Gaussians<T>& g, const PruneSettings<T>& s = {}) {
  std::vector<uint32_t> keep;
  keep.reserve(g.size());
  for (std::size_t i = 0; i < g.size(); ++i) {
    if (sigmoid(g.opacity_logit[i]) < s.min_opacity) continue;
    if (s.max_scale > T(0)) {
      const T longest = std::max({g.log_scale[3 * i], g.log_scale[3 * i + 1], g.log_scale[3 * i + 2]});
      if (std::exp(longest) > s.max_scale) continue;
    }
    keep.push_back(uint32_t(i));
  }
  return keep;
}

// Keeps only the listed Gaussians, in place. `keep` must be strictly increasing,
// so every copy moves data toward the front and never overwrites a later source.
// Works on anything shaped like Gaussians: parameters, gradients, Adam moments.
template <class T>
void compact(Gaussians<T>& g, const std::vector<uint32_t>& keep) {
  const std::size_t n = g.size();
  if (n == 0) return;
  for (auto* v : g.groups()) {
    const std::size_t stride = v->size() / n;  // values per Gaussian in this group
    for (std::size_t j = 0; j < keep.size(); ++j)
      for (std::size_t k = 0; k < stride; ++k) (*v)[j * stride + k] = (*v)[keep[j] * stride + k];
    v->resize(keep.size() * stride);
  }
}

}  // namespace splat
