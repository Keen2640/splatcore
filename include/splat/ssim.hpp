// Structural similarity (SSIM) between two images, and its gradient.
//
// Every pixel and channel gets local statistics under an 11 x 11 Gaussian
// window (sigma 1.5): means mx, my, variances vx, vy and covariance vxy. Then
//
//   S = (2 mx my + C1) (2 vxy + C2) / ((mx^2 + my^2 + C1) (vx + vy + C2))
//
// and the result is the mean of S. The image is zero outside its borders, as in
// the reference 3D Gaussian Splatting loss, so results are same-size.
//
// The window is a linear operator W, and S depends on x only through W x,
// W x^2 and W (x y). The gradient is therefore
//
//   dS/dx = W'(dS/dmx) + 2 x W'(dS/dexx) + y W'(dS/dexy),   exx = W x^2, exy = W (x y)
//
// W' is the transpose of W. With a symmetric window and zero padding W' = W, so
// the backward pass reuses the same blur.
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <vector>

#include "scene.hpp"
#include "thread_pool.hpp"

namespace splat {

constexpr int kSsimRadius = 5;

// The 1D window, normalized to sum to 1. The 2D window is its outer product.
template <class T> std::array<T, 2 * kSsimRadius + 1> ssim_window() {
  std::array<T, 2 * kSsimRadius + 1> w{};
  double sum = 0;
  for (int i = -kSsimRadius; i <= kSsimRadius; ++i) sum += std::exp(-i * i / (2 * 1.5 * 1.5));
  for (int i = -kSsimRadius; i <= kSsimRadius; ++i) w[i + kSsimRadius] = T(std::exp(-i * i / (2 * 1.5 * 1.5)) / sum);
  return w;
}

namespace detail {

// Separable blur of one channel: rows, then columns. Taps outside the image are
// skipped, which is the same as reading zeros there.
//
// Both passes add one weighted tap to a whole output row before moving to the
// next tap. The inner loop then walks contiguous memory, so the compiler can
// vectorize it, including in the column pass, where reading one pixel's taps
// together would jump a full row between reads.
template <class T>
void ssim_blur(const std::vector<T>& in, std::vector<T>& out, int width, int height, ThreadPool& pool) {
  const auto w = ssim_window<T>();
  std::vector<T> rows(in.size());
  out.resize(in.size());
  auto add = [](T* dst, const T* src, T weight, int count) {
    for (int i = 0; i < count; ++i) dst[i] += weight * src[i];
  };
  pool.parallel_for(std::size_t(height), [&](std::size_t y, unsigned) {
    const T* src = in.data() + y * width;
    T* dst = rows.data() + y * width;
    for (int k = -kSsimRadius; k <= kSsimRadius; ++k) {
      const int lo = std::max(0, -k), hi = std::min(width, width - k);  // x + k stays inside the row
      if (lo < hi) add(dst + lo, src + lo + k, w[k + kSsimRadius], hi - lo);
    }
  }, 8);
  pool.parallel_for(std::size_t(height), [&](std::size_t y, unsigned) {
    T* dst = out.data() + y * width;
    std::fill(dst, dst + width, T(0));
    const int lo = std::max(-kSsimRadius, -int(y)), hi = std::min(kSsimRadius, height - 1 - int(y));
    for (int k = lo; k <= hi; ++k)
      add(dst, rows.data() + (std::ptrdiff_t(y) + k) * width, w[k + kSsimRadius], width);
  }, 8);
}

}  // namespace detail

// Mean SSIM of x against y over all pixels and channels. Values are expected in
// about [0, 1] (the constants assume a dynamic range of 1). If grad is given it
// receives d(mean SSIM)/dx. The result does not depend on the thread count.
template <class T>
double ssim(const Image<T>& x, const Image<T>& y, ThreadPool& pool, Image<T>* grad = nullptr) {
  assert(x.width == y.width && x.height == y.height && !x.data.empty());
  const int width = x.width, height = x.height;
  const std::size_t n = std::size_t(width) * height;
  const T c1 = T(0.01 * 0.01), c2 = T(0.03 * 0.03);
  if (grad) *grad = Image<T>(width, height);

  std::vector<T> a(n), b(n), tmp(n), mx, my, exx, eyy, exy;
  std::vector<T> dmx(grad ? n : 0), dexx(grad ? n : 0), dexy(grad ? n : 0);
  double sum = 0;
  for (int ch = 0; ch < 3; ++ch) {
    for (std::size_t p = 0; p < n; ++p) {
      a[p] = x.data[3 * p + ch];
      b[p] = y.data[3 * p + ch];
    }
    detail::ssim_blur(a, mx, width, height, pool);
    detail::ssim_blur(b, my, width, height, pool);
    for (std::size_t p = 0; p < n; ++p) tmp[p] = a[p] * a[p];
    detail::ssim_blur(tmp, exx, width, height, pool);
    for (std::size_t p = 0; p < n; ++p) tmp[p] = b[p] * b[p];
    detail::ssim_blur(tmp, eyy, width, height, pool);
    for (std::size_t p = 0; p < n; ++p) tmp[p] = a[p] * b[p];
    detail::ssim_blur(tmp, exy, width, height, pool);

    for (std::size_t p = 0; p < n; ++p) {
      const T a1 = 2 * mx[p] * my[p] + c1;
      const T a2 = 2 * (exy[p] - mx[p] * my[p]) + c2;
      const T b1 = mx[p] * mx[p] + my[p] * my[p] + c1;
      const T b2 = (exx[p] - mx[p] * mx[p]) + (eyy[p] - my[p] * my[p]) + c2;
      const T inv = T(1) / (b1 * b2);
      const T s = a1 * a2 * inv;
      sum += s;
      if (grad) {
        dexy[p] = 2 * a1 * inv;
        dexx[p] = -s / b2;
        // mx appears in a1 and b1 directly, and in a2 and b2 through vxy and vx.
        dmx[p] = 2 * my[p] * (a2 - a1) * inv + 2 * mx[p] * s * (T(1) / b2 - T(1) / b1);
      }
    }
    if (!grad) continue;
    const T scale = T(1.0 / double(3 * n));
    detail::ssim_blur(dmx, mx, width, height, pool);  // mx, exx, exy reused as outputs
    detail::ssim_blur(dexx, exx, width, height, pool);
    detail::ssim_blur(dexy, exy, width, height, pool);
    for (std::size_t p = 0; p < n; ++p)
      grad->data[3 * p + ch] = scale * (mx[p] + 2 * a[p] * exx[p] + b[p] * exy[p]);
  }
  return sum / double(3 * n);
}

// Adds the structural term of the 3D Gaussian Splatting loss,
//
//   L = (1 - weight) L1 + weight (1 - SSIM),
//
// to an L1 gradient: grad holds dL1/dimg on entry and dL/dimg on return. The
// result is 1 - SSIM. (The paper calls this term D-SSIM and, like its reference
// code, uses 1 - SSIM rather than half of it.)
template <class T>
double add_dssim(const Image<T>& img, const Image<T>& target, T weight, ThreadPool& pool, Image<T>& grad) {
  assert(grad.data.size() == img.data.size());
  Image<T> dssim;
  const double s = ssim(img, target, pool, &dssim);
  for (std::size_t i = 0; i < grad.data.size(); ++i)
    grad.data[i] = (T(1) - weight) * grad.data[i] - weight * dssim.data[i];
  return 1.0 - s;
}

}  // namespace splat
