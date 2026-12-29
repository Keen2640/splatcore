// Image and scene export.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "scene.hpp"

namespace splat {

inline bool write_ppm(const std::string& path, const Image<float>& img) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  std::fprintf(f, "P6\n%d %d\n255\n", img.width, img.height);
  std::vector<unsigned char> row(std::size_t(img.width) * 3);
  for (int y = 0; y < img.height; ++y) {
    for (int x = 0; x < img.width * 3; ++x) {
      float v = img.data[std::size_t(y) * img.width * 3 + x];
      row[x] = (unsigned char)(std::max(0.0f, std::min(1.0f, v)) * 255.0f + 0.5f);
    }
    std::fwrite(row.data(), 1, row.size(), f);
  }
  std::fclose(f);
  return true;
}

// The widely used 32-byte ".splat" layout, so the output also opens in
// existing web viewers: float32 position[3], float32 scale[3],
// uint8 rgba[4], uint8 quat[4] (w, x, y, z mapped from [-1, 1] to [0, 255]).
inline bool write_splat(const std::string& path, const Gaussians<float>& g, float min_opacity = 0.02f) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  auto u8 = [](float v) { return (unsigned char)(std::max(0.0f, std::min(255.0f, v + 0.5f))); };
  for (std::size_t i = 0; i < g.size(); ++i) {
    const float op = sigmoid(g.opacity_logit[i]);
    if (op < min_opacity) continue;
    float pos[3], sc[3];
    for (int k = 0; k < 3; ++k) {
      pos[k] = g.mean[3 * i + k];
      sc[k] = std::exp(g.log_scale[3 * i + k]);
    }
    unsigned char rgba[4], q[4];
    for (int k = 0; k < 3; ++k) rgba[k] = u8(sigmoid(g.color_logit[3 * i + k]) * 255.0f);
    rgba[3] = u8(op * 255.0f);
    const float* qq = &g.quat[4 * i];
    const float n = std::sqrt(qq[0] * qq[0] + qq[1] * qq[1] + qq[2] * qq[2] + qq[3] * qq[3]);
    for (int k = 0; k < 4; ++k) q[k] = u8(qq[k] / n * 128.0f + 128.0f);
    std::fwrite(pos, sizeof(float), 3, f);
    std::fwrite(sc, sizeof(float), 3, f);
    std::fwrite(rgba, 1, 4, f);
    std::fwrite(q, 1, 4, f);
  }
  std::fclose(f);
  return true;
}

// Compact 20-byte snapshot record used by the web viewer's training timeline:
//   int16 position[3]  (value / kPosRange * 32767)
//   int16 log_scale[3] (value / kLogScaleRange * 32767)
//   int8  quat[4]      (normalized, * 127)
//   uint8 rgba[4]
// With a fixed count every snapshot stores all Gaussians in the same order, so
// the viewer can interpolate between snapshots. When densification changes the
// count, each snapshot after the first is followed by one int32 per Gaussian
// (append_sources) and the manifest lists each snapshot's count.
constexpr float kPosRange = 4.0f;
constexpr float kLogScaleRange = 10.0f;
constexpr int kSnapshotRecordBytes = 20;

inline void append_snapshot(FILE* f, const Gaussians<float>& g) {
  auto i16 = [](float v, float range) {
    const float s = std::max(-1.0f, std::min(1.0f, v / range)) * 32767.0f;
    return int16_t(std::lround(s));
  };
  std::vector<unsigned char> rec(g.size() * kSnapshotRecordBytes);
  for (std::size_t i = 0; i < g.size(); ++i) {
    unsigned char* r = rec.data() + i * kSnapshotRecordBytes;
    int16_t p[3], s[3];
    for (int k = 0; k < 3; ++k) {
      p[k] = i16(g.mean[3 * i + k], kPosRange);
      s[k] = i16(g.log_scale[3 * i + k], kLogScaleRange);
    }
    std::memcpy(r, p, 6);
    std::memcpy(r + 6, s, 6);
    const float* q = &g.quat[4 * i];
    const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int k = 0; k < 4; ++k) r[12 + k] = (unsigned char)int8_t(std::lround(q[k] / n * 127.0f));
    for (int k = 0; k < 3; ++k) r[16 + k] = (unsigned char)std::lround(sigmoid(g.color_logit[3 * i + k]) * 255.0f);
    r[19] = (unsigned char)std::lround(sigmoid(g.opacity_logit[i]) * 255.0f);
  }
  std::fwrite(rec.data(), 1, rec.size(), f);
}

// source[i] is the index, in the previous snapshot, of the Gaussian that i is or
// descends from.
inline void append_sources(FILE* f, const std::vector<uint32_t>& source) {
  std::fwrite(source.data(), sizeof(uint32_t), source.size(), f);
}

}  // namespace splat
