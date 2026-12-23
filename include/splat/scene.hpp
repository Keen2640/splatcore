// Gaussian parameters (structure-of-arrays) and a pinhole camera.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "math.hpp"

namespace splat {

// Every per-Gaussian quantity lives in one flat array, so the optimizer can
// treat each group as a single vector and the layout stays cache-friendly.
// Raw (unconstrained) parameters are stored:
//   scale   = exp(log_scale)
//   rot     = normalize(quat)
//   opacity = sigmoid(opacity_logit)
//   rgb     = sigmoid(color_logit)
template <class T> struct Gaussians {
  std::vector<T> mean;           // 3N
  std::vector<T> log_scale;      // 3N
  std::vector<T> quat;           // 4N, (w, x, y, z)
  std::vector<T> opacity_logit;  // N
  std::vector<T> color_logit;    // 3N

  std::size_t size() const { return opacity_logit.size(); }
  void resize(std::size_t n) {
    mean.assign(3 * n, T(0));
    log_scale.assign(3 * n, T(0));
    quat.assign(4 * n, T(0));
    opacity_logit.assign(n, T(0));
    color_logit.assign(3 * n, T(0));
  }
  void zero() {
    for (auto* v : groups()) std::fill(v->begin(), v->end(), T(0));
  }
  std::vector<std::vector<T>*> groups() { return {&mean, &log_scale, &quat, &opacity_logit, &color_logit}; }
  std::vector<const std::vector<T>*> groups() const {
    return {&mean, &log_scale, &quat, &opacity_logit, &color_logit};
  }

  template <class U> Gaussians<U> cast() const {
    Gaussians<U> g;
    auto conv = [](const std::vector<T>& a) { return std::vector<U>(a.begin(), a.end()); };
    g.mean = conv(mean); g.log_scale = conv(log_scale); g.quat = conv(quat);
    g.opacity_logit = conv(opacity_logit); g.color_logit = conv(color_logit);
    return g;
  }
};

// World-to-camera rigid transform plus pinhole intrinsics.
template <class T> struct Camera {
  Mat3<T> R = Mat3<T>::identity();  // world -> camera rotation
  Vec3<T> t{};                      // world -> camera translation
  T fx = 1, fy = 1, cx = 0, cy = 0;
  int width = 0, height = 0;

  // OpenCV convention: +z forward, +y down.
  static Camera look_at(Vec3<T> eye, Vec3<T> target, Vec3<T> up, T fov_y_rad, int w, int h) {
    Vec3<T> f = normalize(target - eye);
    Vec3<T> r = normalize(cross(f, up));
    Vec3<T> d = cross(f, r);
    Camera c;
    c.R[0][0] = r.x; c.R[0][1] = r.y; c.R[0][2] = r.z;
    c.R[1][0] = d.x; c.R[1][1] = d.y; c.R[1][2] = d.z;
    c.R[2][0] = f.x; c.R[2][1] = f.y; c.R[2][2] = f.z;
    c.t = T(-1) * (c.R * eye);
    c.fy = T(0.5) * h / std::tan(T(0.5) * fov_y_rad);
    c.fx = c.fy;
    c.cx = T(0.5) * w;
    c.cy = T(0.5) * h;
    c.width = w;
    c.height = h;
    return c;
  }

  template <class U> Camera<U> cast() const {
    Camera<U> c;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) c.R[i][j] = U(R[i][j]);
    c.t = {U(t.x), U(t.y), U(t.z)};
    c.fx = U(fx); c.fy = U(fy); c.cx = U(cx); c.cy = U(cy);
    c.width = width; c.height = height;
    return c;
  }
};

// RGB image, row-major, 3 channels interleaved.
template <class T> struct Image {
  int width = 0, height = 0;
  std::vector<T> data;
  Image() = default;
  Image(int w, int h) : width(w), height(h), data(std::size_t(w) * h * 3, T(0)) {}
};

}  // namespace splat
