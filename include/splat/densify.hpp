// Densification by cloning: find small Gaussians whose position the loss keeps
// pulling on, and duplicate them so the optimizer has two to move apart.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "rasterizer.hpp"

namespace splat {

// Running mean, per Gaussian, of the length of dL/d(screen position).
struct DensityStats {
  std::vector<double> sum;
  std::vector<uint32_t> views;  // number of renders in which it was visible

  // Call again after anything that changes the Gaussian count.
  void reset(std::size_t n) {
    sum.assign(n, 0);
    views.assign(n, 0);
  }
  // screen_grad holds (dL/du, dL/dv) in pixels, from render_backward. It is
  // rescaled to normalized device coordinates, where the image spans [-1, 1],
  // so that one threshold means the same thing at every resolution (for a loss
  // averaged over pixels).
  template <class T>
  void add(const ForwardState<T>& st, const std::vector<T>& screen_grad, int width, int height) {
    for (std::size_t i = 0; i < sum.size(); ++i) {
      if (!st.proj[i].valid) continue;  // culled or off screen: not an observation
      sum[i] += std::hypot(0.5 * width * double(screen_grad[2 * i]), 0.5 * height * double(screen_grad[2 * i + 1]));
      ++views[i];
    }
  }
  double mean(std::size_t i) const { return views[i] ? sum[i] / views[i] : 0.0; }
};

template <class T> struct CloneSettings {
  // Clone at or above this mean gradient length. 2e-4 is the value in the 3D
  // Gaussian Splatting paper; it has not been tuned for this trainer.
  double grad_threshold = 2e-4;
  // Only if the longest axis, in world units, is at most this. Larger ones are
  // for splitting. 0.02 is about 1% of the radius of the procedural scene.
  T max_scale = T(0.02);
};

// Ids of the Gaussians to clone, in increasing order.
template <class T>
std::vector<uint32_t> clone_select(const Gaussians<T>& g, const DensityStats& stats, const CloneSettings<T>& s = {}) {
  std::vector<uint32_t> ids;
  for (std::size_t i = 0; i < g.size(); ++i) {
    if (stats.views[i] == 0 || stats.mean(i) < s.grad_threshold) continue;
    const T longest = std::max({g.log_scale[3 * i], g.log_scale[3 * i + 1], g.log_scale[3 * i + 2]});
    if (std::exp(longest) <= s.max_scale) ids.push_back(uint32_t(i));
  }
  return ids;
}

// Appends a copy of each listed Gaussian; existing ones keep their ids.
template <class T>
void append_copies(Gaussians<T>& g, const std::vector<uint32_t>& ids) {
  const std::size_t n = g.size();
  if (n == 0) return;
  for (auto* v : g.groups()) {
    const std::size_t stride = v->size() / n;
    v->reserve(v->size() + ids.size() * stride);
    for (uint32_t id : ids)
      for (std::size_t k = 0; k < stride; ++k) v->push_back((*v)[id * stride + k]);
  }
}

// Appends `count` all-zero entries, for gradients and Adam moments.
template <class T>
void append_zeros(Gaussians<T>& g, std::size_t count) {
  const std::size_t n = g.size();
  if (n == 0) return;
  for (auto* v : g.groups()) v->resize(v->size() + count * (v->size() / n), T(0));
}

}  // namespace splat
