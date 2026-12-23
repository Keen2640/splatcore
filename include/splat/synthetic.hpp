// Procedural scenes and camera rigs for tests, benchmarks and training.
#pragma once
#include <cmath>
#include <random>

#include "scene.hpp"

namespace splat {

template <class T> inline T logit(T p) { return std::log(p / (T(1) - p)); }

inline Vec3<float> hue_to_rgb(float h) {
  auto f = [&](float n) {
    float k = std::fmod(n + h * 6.0f, 6.0f);
    return 1.0f - std::max(0.0f, std::min({k, 4.0f - k, 1.0f}));
  };
  return {f(5), f(3), f(1)};
}

// Random Gaussians inside a cube of half-size `extent`.
template <class T>
Gaussians<T> random_gaussians(std::size_t n, T extent, T scale, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<T> u(-1, 1), u01(0.05, 0.95);
  std::normal_distribution<T> nrm(0, 1);
  Gaussians<T> g;
  g.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      g.mean[3 * i + k] = extent * u(rng);
      g.log_scale[3 * i + k] = std::log(scale * (T(0.5) + T(0.5) * (u(rng) + 1)));
      g.color_logit[3 * i + k] = logit(u01(rng));
    }
    for (int k = 0; k < 4; ++k) g.quat[4 * i + k] = nrm(rng);
    g.opacity_logit[i] = logit(T(0.3) + T(0.6) * u01(rng));
  }
  return g;
}

// A rainbow (3,2) torus knot over a two-tone checkered disc: thin anisotropic
// structure plus high-frequency texture, a demanding target for the optimizer.
inline Gaussians<float> torus_knot_scene(std::size_t knot_n, std::size_t floor_n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0, 1);
  std::normal_distribution<float> nrm(0, 1);
  Gaussians<float> g;
  g.resize(knot_n + floor_n);
  const float p = 3, q = 2;
  for (std::size_t i = 0; i < knot_n; ++i) {
    const float t = 2.0f * float(M_PI) * (float(i) + u(rng)) / float(knot_n);
    const float r = 0.9f + 0.35f * std::cos(q * t);
    Vec3<float> c{r * std::cos(p * t), 0.35f * std::sin(q * t) - 0.1f, r * std::sin(p * t)};
    // Tube offset so the knot has thickness.
    const float a = 2.0f * float(M_PI) * u(rng), rad = 0.11f * std::sqrt(u(rng));
    Vec3<float> off{rad * std::cos(a), rad * std::sin(a), rad * nrm(rng) * 0.5f};
    Vec3<float> m = c + off;
    g.mean[3 * i] = m.x; g.mean[3 * i + 1] = m.y; g.mean[3 * i + 2] = m.z;
    for (int k = 0; k < 3; ++k) g.log_scale[3 * i + k] = std::log(0.035f + 0.02f * u(rng));
    for (int k = 0; k < 4; ++k) g.quat[4 * i + k] = nrm(rng);
    Vec3<float> rgb = hue_to_rgb(t / (2.0f * float(M_PI)));
    g.color_logit[3 * i] = logit(0.05f + 0.9f * rgb.x);
    g.color_logit[3 * i + 1] = logit(0.05f + 0.9f * rgb.y);
    g.color_logit[3 * i + 2] = logit(0.05f + 0.9f * rgb.z);
    g.opacity_logit[i] = logit(0.85f);
  }
  for (std::size_t j = 0; j < floor_n; ++j) {
    const std::size_t i = knot_n + j;
    const float rr = 1.9f * std::sqrt(u(rng)), th = 2.0f * float(M_PI) * u(rng);
    const float x = rr * std::cos(th), z = rr * std::sin(th);
    g.mean[3 * i] = x; g.mean[3 * i + 1] = 0.75f; g.mean[3 * i + 2] = z;  // +y is down
    g.log_scale[3 * i] = std::log(0.07f);
    g.log_scale[3 * i + 1] = std::log(0.008f);  // flat discs
    g.log_scale[3 * i + 2] = std::log(0.07f);
    g.quat[4 * i] = 1;
    const bool check = (int(std::floor(x * 2.5f)) + int(std::floor(z * 2.5f))) & 1;
    const float v = check ? 0.85f : 0.18f;
    g.color_logit[3 * i] = logit(v);
    g.color_logit[3 * i + 1] = logit(v * 0.95f);
    g.color_logit[3 * i + 2] = logit(std::min(0.95f, v * 1.05f));
    g.opacity_logit[i] = logit(0.9f);
  }
  return g;
}

// Cameras on a sphere around the origin (upper hemisphere, looking at the center).
inline std::vector<Camera<float>> orbit_cameras(int count, float radius, int w, int h, uint32_t seed,
                                                float fov_deg = 50) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0, 1);
  std::vector<Camera<float>> cams;
  const float golden = float(M_PI) * (3.0f - std::sqrt(5.0f));
  for (int i = 0; i < count; ++i) {
    const float elev = 0.15f + 0.9f * (float(i) + u(rng) * 0.5f) / float(count);  // radians above horizon
    const float az = golden * float(i);
    Vec3<float> eye{radius * std::cos(elev) * std::cos(az), -radius * std::sin(elev),
                    radius * std::cos(elev) * std::sin(az)};
    cams.push_back(Camera<float>::look_at(eye, {0, 0.1f, 0}, {0, -1, 0}, fov_deg * float(M_PI) / 180, w, h));
  }
  return cams;
}

}  // namespace splat
