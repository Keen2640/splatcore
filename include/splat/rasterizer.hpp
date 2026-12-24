// Differentiable tile-based 3D Gaussian Splatting rasterizer (CPU reference).
//
// Forward:  project each 3D Gaussian to a 2D screen-space Gaussian (EWA
//           splatting), bin it into 16x16 tiles, depth-sort, and alpha-blend
//           front to back with early termination.
// Backward: hand-derived vector-Jacobian products through compositing,
//           the 2D conic, the projection Jacobian, the 3D covariance
//           R S S^T R^T, the quaternion and every activation.
//
// Every stage is written to map 1:1 onto a GPU kernel later (one thread per
// pixel for rasterization, one per Gaussian for projection), so this file is
// also the numerical ground truth for the Metal/WebGPU ports.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <type_traits>
#include <vector>

#include "math.hpp"
#include "radix_sort.hpp"
#include "scene.hpp"
#include "thread_pool.hpp"

namespace splat {

constexpr int kTile = 16;

template <class T> struct RasterSettings {
  Vec3<T> background{0, 0, 0};
  T near_plane = T(0.2);
  T low_pass = T(0.3);           // added to the 2D covariance diagonal (anti-aliasing)
  T min_alpha = T(1) / T(255);   // contributions below this are skipped
  T max_alpha = T(0.99);         // clamp to keep the transmittance invertible
  T min_transmittance = T(1e-4); // early termination threshold
};

// Per-Gaussian screen-space result of the projection stage.
template <class T> struct Projected {
  T u = 0, v = 0, depth = 0;
  T conic_a = 0, conic_b = 0, conic_c = 0;  // inverse 2D covariance [[a b][b c]]
  T opacity = 0;
  Vec3<T> rgb{};
  int tx0 = 0, ty0 = 0, tx1 = 0, ty1 = 0;   // tile bounding box, [tx0, tx1)
  bool valid = false;
};

// Everything the backward pass needs from the forward pass.
template <class T> struct ForwardState {
  std::vector<Projected<T>> proj;
  std::vector<uint32_t> tile_offset;   // CSR offsets, size tiles+1
  std::vector<uint32_t> tile_list;     // Gaussian ids, depth-sorted within each tile
  std::vector<T> final_T;              // per-pixel transmittance after compositing
  std::vector<uint32_t> n_contrib;     // per-pixel number of list entries walked
  int tiles_x = 0, tiles_y = 0;
  std::size_t num_visible = 0;
  // Depth-sort buffers, kept so repeated renders do not reallocate them.
  using DepthKey = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  std::vector<SortItem<DepthKey>> sort_items, sort_scratch;
};

namespace detail {

template <class T> struct Cov2 { T A, B, C; };

// 2x3 matrix stored as rows.
template <class T> struct Mat23 { T m[2][3]{}; };

template <class T> struct ProjectionCache {
  Vec3<T> tc;       // camera-space mean
  Mat3<T> Rq;       // rotation from quaternion
  Vec3<T> S;        // scales
  Mat3<T> M;        // Rq * diag(S)
  Mat3<T> Sigma3;   // M M^T
  Mat23<T> J;       // projection Jacobian
  Mat23<T> TT;      // J * R_cam
  Cov2<T> cov2;
  Vec4<T> qn;       // normalized quaternion
  T qnorm;
};

template <class T>
inline bool project_one(const Gaussians<T>& g, std::size_t i, const Camera<T>& cam,
                        const RasterSettings<T>& rs, ProjectionCache<T>& pc) {
  Vec3<T> mu{g.mean[3 * i], g.mean[3 * i + 1], g.mean[3 * i + 2]};
  pc.tc = cam.R * mu + cam.t;
  const T x = pc.tc.x, y = pc.tc.y, z = pc.tc.z;
  if (z < rs.near_plane) return false;

  Vec4<T> q{g.quat[4 * i], g.quat[4 * i + 1], g.quat[4 * i + 2], g.quat[4 * i + 3]};
  pc.qnorm = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  const T inv = T(1) / pc.qnorm;
  pc.qn = {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
  pc.Rq = quat_to_mat(pc.qn);
  for (int k = 0; k < 3; ++k) pc.S[k] = std::exp(g.log_scale[3 * i + k]);
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) pc.M[r][c] = pc.Rq[r][c] * pc.S[c];
  pc.Sigma3 = pc.M * transpose(pc.M);

  const T iz = T(1) / z, iz2 = iz * iz;
  pc.J = {};
  pc.J.m[0][0] = cam.fx * iz;
  pc.J.m[0][2] = -cam.fx * x * iz2;
  pc.J.m[1][1] = cam.fy * iz;
  pc.J.m[1][2] = -cam.fy * y * iz2;
  for (int r = 0; r < 2; ++r)
    for (int c = 0; c < 3; ++c) {
      T s = 0;
      for (int k = 0; k < 3; ++k) s += pc.J.m[r][k] * cam.R[k][c];
      pc.TT.m[r][c] = s;
    }
  // cov2 = TT * Sigma3 * TT^T
  T TS[2][3];
  for (int r = 0; r < 2; ++r)
    for (int c = 0; c < 3; ++c) {
      T s = 0;
      for (int k = 0; k < 3; ++k) s += pc.TT.m[r][k] * pc.Sigma3[k][c];
      TS[r][c] = s;
    }
  T C2[2][2];
  for (int r = 0; r < 2; ++r)
    for (int c = 0; c < 2; ++c) {
      T s = 0;
      for (int k = 0; k < 3; ++k) s += TS[r][k] * pc.TT.m[c][k];
      C2[r][c] = s;
    }
  pc.cov2 = {C2[0][0] + rs.low_pass, T(0.5) * (C2[0][1] + C2[1][0]), C2[1][1] + rs.low_pass};
  return true;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
template <class T>
void render_forward(const Gaussians<T>& g, const Camera<T>& cam, const RasterSettings<T>& rs,
                    ThreadPool& pool, Image<T>& out, ForwardState<T>& st) {
  const std::size_t n = g.size();
  const int W = cam.width, H = cam.height;
  st.tiles_x = (W + kTile - 1) / kTile;
  st.tiles_y = (H + kTile - 1) / kTile;
  const int num_tiles = st.tiles_x * st.tiles_y;
  st.proj.assign(n, Projected<T>{});

  // 1. Projection: one task per Gaussian.
  pool.parallel_for(n, [&](std::size_t i, unsigned) {
    detail::ProjectionCache<T> pc;
    Projected<T>& p = st.proj[i];
    p.valid = false;
    if (!detail::project_one(g, i, cam, rs, pc)) return;
    const auto [A, B, C] = pc.cov2;
    const T det = A * C - B * B;
    if (det <= T(0)) return;
    const T idet = T(1) / det;
    p.conic_a = C * idet;
    p.conic_b = -B * idet;
    p.conic_c = A * idet;
    const T z = pc.tc.z;
    p.u = cam.fx * pc.tc.x / z + cam.cx;
    p.v = cam.fy * pc.tc.y / z + cam.cy;
    p.depth = z;
    const T mid = T(0.5) * (A + C);
    const T lambda = mid + std::sqrt(std::max(T(0.1), mid * mid - det));
    const T radius = std::ceil(T(3) * std::sqrt(lambda));
    // Pixel centers sit at integer + 0.5, so tile k covers [16k, 16k+16).
    p.tx0 = std::max(0, int(std::floor((p.u - radius) / kTile)));
    p.ty0 = std::max(0, int(std::floor((p.v - radius) / kTile)));
    p.tx1 = std::min(st.tiles_x, int(std::floor((p.u + radius) / kTile)) + 1);
    p.ty1 = std::min(st.tiles_y, int(std::floor((p.v + radius) / kTile)) + 1);
    if (p.tx0 >= p.tx1 || p.ty0 >= p.ty1) return;
    p.opacity = sigmoid(g.opacity_logit[i]);
    p.rgb = {sigmoid(g.color_logit[3 * i]), sigmoid(g.color_logit[3 * i + 1]), sigmoid(g.color_logit[3 * i + 2])};
    p.valid = true;
  }, 256);

  // 2. Global depth sort of visible Gaussians (equal depths keep id order),
  //    then stable CSR binning, so each tile's list comes out already sorted
  //    front to back.
  st.sort_items.clear();
  st.sort_items.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    if (st.proj[i].valid) st.sort_items.push_back({float_key(st.proj[i].depth), uint32_t(i)});
  st.num_visible = st.sort_items.size();
  radix_sort(st.sort_items, st.sort_scratch, pool);

  st.tile_offset.assign(num_tiles + 1, 0);
  for (const auto& item : st.sort_items) {
    const auto& p = st.proj[item.id];
    for (int ty = p.ty0; ty < p.ty1; ++ty)
      for (int tx = p.tx0; tx < p.tx1; ++tx) ++st.tile_offset[ty * st.tiles_x + tx + 1];
  }
  for (int t = 0; t < num_tiles; ++t) st.tile_offset[t + 1] += st.tile_offset[t];
  st.tile_list.resize(st.tile_offset[num_tiles]);
  std::vector<uint32_t> cursor(st.tile_offset.begin(), st.tile_offset.end() - 1);
  for (const auto& item : st.sort_items) {
    const uint32_t id = item.id;
    const auto& p = st.proj[id];
    for (int ty = p.ty0; ty < p.ty1; ++ty)
      for (int tx = p.tx0; tx < p.tx1; ++tx) st.tile_list[cursor[ty * st.tiles_x + tx]++] = id;
  }

  // 3. Rasterize: one task per tile, one sequential loop per pixel.
  out = Image<T>(W, H);
  st.final_T.assign(std::size_t(W) * H, T(1));
  st.n_contrib.assign(std::size_t(W) * H, 0);
  pool.parallel_for(std::size_t(num_tiles), [&](std::size_t tile, unsigned) {
    const int tx = int(tile) % st.tiles_x, ty = int(tile) / st.tiles_x;
    const uint32_t begin = st.tile_offset[tile], end = st.tile_offset[tile + 1];
    for (int py = ty * kTile; py < std::min(H, (ty + 1) * kTile); ++py)
      for (int px = tx * kTile; px < std::min(W, (tx + 1) * kTile); ++px) {
        const T fx = T(px) + T(0.5), fy = T(py) + T(0.5);
        T Tr = 1, cr = 0, cg = 0, cb = 0;
        uint32_t last = 0;
        for (uint32_t k = begin; k < end; ++k) {
          const auto& p = st.proj[st.tile_list[k]];
          const T dx = fx - p.u, dy = fy - p.v;
          const T power = T(-0.5) * (p.conic_a * dx * dx + p.conic_c * dy * dy) - p.conic_b * dx * dy;
          if (power > T(0)) continue;
          const T alpha = std::min(rs.max_alpha, p.opacity * std::exp(power));
          if (alpha < rs.min_alpha) continue;
          const T nextT = Tr * (T(1) - alpha);
          if (nextT < rs.min_transmittance) break;
          const T w = alpha * Tr;
          cr += w * p.rgb.x; cg += w * p.rgb.y; cb += w * p.rgb.z;
          Tr = nextT;
          last = k - begin + 1;
        }
        const std::size_t pix = std::size_t(py) * W + px;
        st.final_T[pix] = Tr;
        st.n_contrib[pix] = last;
        out.data[3 * pix + 0] = cr + Tr * rs.background.x;
        out.data[3 * pix + 1] = cg + Tr * rs.background.y;
        out.data[3 * pix + 2] = cb + Tr * rs.background.z;
      }
  });
}

// Expected depth and accumulated opacity per pixel, using the same blending
// weights as the color pass:  D = sum(w_i z_i) / sum(w_i).
// Must be called right after render_forward with the same inputs.
template <class T>
void render_depth(const Camera<T>& cam, const RasterSettings<T>& rs, ThreadPool& pool,
                  const ForwardState<T>& st, std::vector<T>& depth, std::vector<T>& opacity) {
  const int W = cam.width, H = cam.height;
  depth.assign(std::size_t(W) * H, T(0));
  opacity.assign(std::size_t(W) * H, T(0));
  pool.parallel_for(std::size_t(st.tiles_x) * st.tiles_y, [&](std::size_t tile, unsigned) {
    const int tx = int(tile) % st.tiles_x, ty = int(tile) / st.tiles_x;
    const uint32_t begin = st.tile_offset[tile];
    for (int py = ty * kTile; py < std::min(H, (ty + 1) * kTile); ++py)
      for (int px = tx * kTile; px < std::min(W, (tx + 1) * kTile); ++px) {
        const std::size_t pix = std::size_t(py) * W + px;
        const T fx = T(px) + T(0.5), fy = T(py) + T(0.5);
        T Tr = 1, d = 0;
        for (uint32_t k = 0; k < st.n_contrib[pix]; ++k) {
          const auto& p = st.proj[st.tile_list[begin + k]];
          const T dx = fx - p.u, dy = fy - p.v;
          const T power = T(-0.5) * (p.conic_a * dx * dx + p.conic_c * dy * dy) - p.conic_b * dx * dy;
          if (power > T(0)) continue;
          const T alpha = std::min(rs.max_alpha, p.opacity * std::exp(power));
          if (alpha < rs.min_alpha) continue;
          d += alpha * Tr * p.depth;
          Tr *= (T(1) - alpha);
        }
        const T acc = T(1) - Tr;
        opacity[pix] = acc;
        depth[pix] = acc > T(1e-6) ? d / acc : T(0);
      }
  });
}

// ---------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------
// Given dL/dImage, accumulates dL/dParams into `grad` (which is resized and
// zeroed). Screen-space gradients are first accumulated into per-thread
// buffers (the CPU analogue of atomicAdd), then reduced.
template <class T>
void render_backward(const Gaussians<T>& g, const Camera<T>& cam, const RasterSettings<T>& rs,
                     ThreadPool& pool, const ForwardState<T>& st, const Image<T>& dL_dimg,
                     Gaussians<T>& grad) {
  const std::size_t n = g.size();
  const int W = cam.width, H = cam.height;
  constexpr int kStride = 9;  // du dv da db dc dopacity dr dg db
  const unsigned nt = pool.size();
  std::vector<std::vector<T>> buf(nt, std::vector<T>(n * kStride, T(0)));

  pool.parallel_for(std::size_t(st.tiles_x) * st.tiles_y, [&](std::size_t tile, unsigned tid) {
    T* gb = buf[tid].data();
    const int tx = int(tile) % st.tiles_x, ty = int(tile) / st.tiles_x;
    const uint32_t begin = st.tile_offset[tile];
    for (int py = ty * kTile; py < std::min(H, (ty + 1) * kTile); ++py)
      for (int px = tx * kTile; px < std::min(W, (tx + 1) * kTile); ++px) {
        const std::size_t pix = std::size_t(py) * W + px;
        const T fx = T(px) + T(0.5), fy = T(py) + T(0.5);
        const T gr = dL_dimg.data[3 * pix], gg = dL_dimg.data[3 * pix + 1], gbl = dL_dimg.data[3 * pix + 2];
        T Tr = st.final_T[pix];
        // Color of everything behind the current Gaussian (normalized), starting with the background.
        T ar = rs.background.x, ag = rs.background.y, ab = rs.background.z;
        for (int k = int(st.n_contrib[pix]) - 1; k >= 0; --k) {
          const uint32_t id = st.tile_list[begin + k];
          const auto& p = st.proj[id];
          const T dx = fx - p.u, dy = fy - p.v;
          const T power = T(-0.5) * (p.conic_a * dx * dx + p.conic_c * dy * dy) - p.conic_b * dx * dy;
          if (power > T(0)) continue;
          const T G = std::exp(power);
          const T raw_alpha = p.opacity * G;
          const T alpha = std::min(rs.max_alpha, raw_alpha);
          if (alpha < rs.min_alpha) continue;
          Tr = Tr / (T(1) - alpha);  // transmittance in front of this Gaussian
          const T w = alpha * Tr;
          T* d = gb + std::size_t(id) * kStride;
          d[6] += w * gr; d[7] += w * gg; d[8] += w * gbl;
          const T dL_dalpha = Tr * ((p.rgb.x - ar) * gr + (p.rgb.y - ag) * gg + (p.rgb.z - ab) * gbl);
          ar = alpha * p.rgb.x + (T(1) - alpha) * ar;
          ag = alpha * p.rgb.y + (T(1) - alpha) * ag;
          ab = alpha * p.rgb.z + (T(1) - alpha) * ab;
          if (raw_alpha >= rs.max_alpha) continue;  // clamped: no gradient through alpha
          d[5] += dL_dalpha * G;
          const T dL_dpower = dL_dalpha * p.opacity * G;
          // power = -0.5 (a dx^2 + c dy^2) - b dx dy
          d[2] += dL_dpower * T(-0.5) * dx * dx;
          d[3] += dL_dpower * (-dx * dy);
          d[4] += dL_dpower * T(-0.5) * dy * dy;
          const T dL_ddx = dL_dpower * (-p.conic_a * dx - p.conic_b * dy);
          const T dL_ddy = dL_dpower * (-p.conic_b * dx - p.conic_c * dy);
          d[0] -= dL_ddx;  // dx = px - u
          d[1] -= dL_ddy;
        }
      }
  });

  grad.resize(n);
  pool.parallel_for(n, [&](std::size_t i, unsigned) {
    const auto& p = st.proj[i];
    if (!p.valid) return;
    T s[kStride] = {};
    for (unsigned t = 0; t < nt; ++t)
      for (int k = 0; k < kStride; ++k) s[k] += buf[t][i * kStride + k];
    const T dL_du = s[0], dL_dv = s[1];

    // Activations.
    grad.opacity_logit[i] = s[5] * p.opacity * (T(1) - p.opacity);
    const T rgb[3] = {p.rgb.x, p.rgb.y, p.rgb.z};
    for (int c = 0; c < 3; ++c) grad.color_logit[3 * i + c] = s[6 + c] * rgb[c] * (T(1) - rgb[c]);

    detail::ProjectionCache<T> pc;
    detail::project_one(g, i, cam, rs, pc);

    // Conic K = inverse(cov2):  dL/dcov2 = -K Gk K, with Gk symmetric and
    // the off-diagonal gradient split across both entries.
    const T K[2][2] = {{p.conic_a, p.conic_b}, {p.conic_b, p.conic_c}};
    const T Gk[2][2] = {{s[2], T(0.5) * s[3]}, {T(0.5) * s[3], s[4]}};
    T KG[2][2], G2[2][2];
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 2; ++c) KG[r][c] = K[r][0] * Gk[0][c] + K[r][1] * Gk[1][c];
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 2; ++c) G2[r][c] = -(KG[r][0] * K[0][c] + KG[r][1] * K[1][c]);

    // cov2 = TT Sigma3 TT^T  ->  dSigma3 = TT^T G2 TT,  dTT = 2 G2 TT Sigma3.
    Mat3<T> G3;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        T v = 0;
        for (int r = 0; r < 2; ++r)
          for (int c = 0; c < 2; ++c) v += pc.TT.m[r][a] * G2[r][c] * pc.TT.m[c][b];
        G3[a][b] = v;
      }
    T dTT[2][3];
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 3; ++c) {
        T v = 0;
        for (int k = 0; k < 2; ++k)
          for (int m = 0; m < 3; ++m) v += G2[r][k] * pc.TT.m[k][m] * pc.Sigma3[m][c];
        dTT[r][c] = T(2) * v;
      }
    // TT = J R_cam  ->  dJ = dTT R_cam^T.
    T dJ[2][3];
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 3; ++c) {
        T v = 0;
        for (int k = 0; k < 3; ++k) v += dTT[r][k] * cam.R[c][k];
        dJ[r][c] = v;
      }

    // Camera-space mean: through both the pixel position and the Jacobian.
    const T x = pc.tc.x, y = pc.tc.y, z = pc.tc.z;
    const T iz = T(1) / z, iz2 = iz * iz, iz3 = iz2 * iz;
    Vec3<T> dtc{};
    dtc.x = dL_du * cam.fx * iz + dJ[0][2] * (-cam.fx * iz2);
    dtc.y = dL_dv * cam.fy * iz + dJ[1][2] * (-cam.fy * iz2);
    dtc.z = dL_du * (-cam.fx * x * iz2) + dL_dv * (-cam.fy * y * iz2) + dJ[0][0] * (-cam.fx * iz2) +
            dJ[0][2] * (T(2) * cam.fx * x * iz3) + dJ[1][1] * (-cam.fy * iz2) +
            dJ[1][2] * (T(2) * cam.fy * y * iz3);
    const Vec3<T> dmu = transpose(cam.R) * dtc;
    grad.mean[3 * i] = dmu.x; grad.mean[3 * i + 1] = dmu.y; grad.mean[3 * i + 2] = dmu.z;

    // Sigma3 = M M^T -> dM = 2 G3 M;  M = Rq diag(S).
    Mat3<T> dM = G3 * pc.M;
    Mat3<T> dRq;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) {
        dM[r][c] *= T(2);
        dRq[r][c] = dM[r][c] * pc.S[c];
      }
    for (int c = 0; c < 3; ++c) {
      T dS = 0;
      for (int r = 0; r < 3; ++r) dS += pc.Rq[r][c] * dM[r][c];
      grad.log_scale[3 * i + c] = dS * pc.S[c];
    }
    // Quaternion: through the rotation matrix, then through normalization.
    const Vec4<T> dqn = quat_to_mat_vjp(pc.qn, dRq);
    const T proj_len = pc.qn.w * dqn.w + pc.qn.x * dqn.x + pc.qn.y * dqn.y + pc.qn.z * dqn.z;
    const T inv = T(1) / pc.qnorm;
    grad.quat[4 * i + 0] = (dqn.w - pc.qn.w * proj_len) * inv;
    grad.quat[4 * i + 1] = (dqn.x - pc.qn.x * proj_len) * inv;
    grad.quat[4 * i + 2] = (dqn.y - pc.qn.y * proj_len) * inv;
    grad.quat[4 * i + 3] = (dqn.z - pc.qn.z * proj_len) * inv;
  }, 256);
}

}  // namespace splat
