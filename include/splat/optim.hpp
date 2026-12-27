// Adam with one learning rate per parameter group, plus image losses.
#pragma once
#include <cmath>
#include <vector>

#include "densify.hpp"
#include "prune.hpp"
#include "scene.hpp"

namespace splat {

struct AdamGroupLR {
  float mean = 1.6e-3f, log_scale = 5e-3f, quat = 1e-3f, opacity = 5e-2f, color = 1e-2f;
};

class Adam {
 public:
  explicit Adam(const Gaussians<float>& g, AdamGroupLR lr = {}) : lr_(lr) { reset(g); }
  void reset(const Gaussians<float>& g) {
    m_ = g.cast<float>();
    m_.zero();
    v_ = m_;
    t_ = 0;
  }
  void set_mean_lr(float lr) { lr_.mean = lr; }
  // Call with the same `keep` as compact() on the parameters, so survivor j
  // keeps its own moments. The step count t_ (bias correction) is unchanged.
  void compact(const std::vector<uint32_t>& keep) {
    splat::compact(m_, keep);
    splat::compact(v_, keep);
  }

  // Call after append_copies() on the parameters. New Gaussians start with zero
  // moments; t_ is shared, so their first steps use the current bias correction.
  void extend(std::size_t count) {
    append_zeros(m_, count);
    append_zeros(v_, count);
  }

  void step(Gaussians<float>& p, const Gaussians<float>& grad) {
    ++t_;
    const float lrs[5] = {lr_.mean, lr_.log_scale, lr_.quat, lr_.opacity, lr_.color};
    auto P = p.groups();
    auto G = grad.groups();
    auto M = m_.groups();
    auto V = v_.groups();
    const float bc1 = 1.0f - std::pow(b1_, float(t_)), bc2 = 1.0f - std::pow(b2_, float(t_));
    for (int k = 0; k < 5; ++k) {
      auto& pp = *P[k];
      const auto& gg = *G[k];
      auto& mm = *M[k];
      auto& vv = *V[k];
      const float step = lrs[k] * std::sqrt(bc2) / bc1;
      for (std::size_t i = 0; i < pp.size(); ++i) {
        mm[i] = b1_ * mm[i] + (1 - b1_) * gg[i];
        vv[i] = b2_ * vv[i] + (1 - b2_) * gg[i] * gg[i];
        pp[i] -= step * mm[i] / (std::sqrt(vv[i]) + eps_);
      }
    }
  }

  Gaussians<float>& first_moment() { return m_; }
  Gaussians<float>& second_moment() { return v_; }

 private:
  AdamGroupLR lr_;
  Gaussians<float> m_, v_;
  long t_ = 0;
  float b1_ = 0.9f, b2_ = 0.999f, eps_ = 1e-15f;
};

// Mean absolute error and its gradient.
inline float l1_loss(const Image<float>& a, const Image<float>& b, Image<float>* grad) {
  double s = 0;
  const float inv = 1.0f / float(a.data.size());
  if (grad) *grad = Image<float>(a.width, a.height);
  for (std::size_t i = 0; i < a.data.size(); ++i) {
    const float d = a.data[i] - b.data[i];
    s += std::fabs(d);
    if (grad) grad->data[i] = (d > 0 ? inv : (d < 0 ? -inv : 0.0f));
  }
  return float(s / double(a.data.size()));
}

inline float psnr(const Image<float>& a, const Image<float>& b) {
  double mse = 0;
  for (std::size_t i = 0; i < a.data.size(); ++i) {
    const double d = std::max(0.0f, std::min(1.0f, a.data[i])) - b.data[i];
    mse += d * d;
  }
  mse /= double(a.data.size());
  return float(10.0 * std::log10(1.0 / std::max(mse, 1e-12)));
}

}  // namespace splat
