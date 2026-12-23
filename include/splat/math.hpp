// Small fixed-size linear algebra used by the rasterizer.
// Everything is templated on the scalar type so the same code runs in
// float (fast path) and double (finite-difference gradient checks).
#pragma once
#include <cmath>
#include <cstddef>

namespace splat {

template <class T> struct Vec2 { T x{}, y{}; };
template <class T> struct Vec3 {
  T x{}, y{}, z{};
  T& operator[](int i) { return (&x)[i]; }
  const T& operator[](int i) const { return (&x)[i]; }
};
template <class T> struct Vec4 { T w{}, x{}, y{}, z{}; };  // quaternion (w, x, y, z)

template <class T> inline Vec3<T> operator+(Vec3<T> a, Vec3<T> b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
template <class T> inline Vec3<T> operator-(Vec3<T> a, Vec3<T> b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
template <class T> inline Vec3<T> operator*(T s, Vec3<T> a) { return {s * a.x, s * a.y, s * a.z}; }
template <class T> inline T dot(Vec3<T> a, Vec3<T> b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class T> inline Vec3<T> cross(Vec3<T> a, Vec3<T> b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class T> inline Vec3<T> normalize(Vec3<T> a) { return (T(1) / std::sqrt(dot(a, a))) * a; }

// Row-major 3x3 matrix.
template <class T> struct Mat3 {
  T m[3][3]{};
  static Mat3 identity() { Mat3 r; r.m[0][0] = r.m[1][1] = r.m[2][2] = T(1); return r; }
  T* operator[](int i) { return m[i]; }
  const T* operator[](int i) const { return m[i]; }
};

template <class T> inline Mat3<T> operator*(const Mat3<T>& a, const Mat3<T>& b) {
  Mat3<T> r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      T s = 0;
      for (int k = 0; k < 3; ++k) s += a[i][k] * b[k][j];
      r[i][j] = s;
    }
  return r;
}
template <class T> inline Mat3<T> transpose(const Mat3<T>& a) {
  Mat3<T> r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) r[i][j] = a[j][i];
  return r;
}
template <class T> inline Vec3<T> operator*(const Mat3<T>& a, Vec3<T> v) {
  return {a[0][0] * v.x + a[0][1] * v.y + a[0][2] * v.z,
          a[1][0] * v.x + a[1][1] * v.y + a[1][2] * v.z,
          a[2][0] * v.x + a[2][1] * v.y + a[2][2] * v.z};
}

// Rotation matrix from a unit quaternion (w, x, y, z).
template <class T> inline Mat3<T> quat_to_mat(Vec4<T> q) {
  const T w = q.w, x = q.x, y = q.y, z = q.z;
  Mat3<T> r;
  r[0][0] = 1 - 2 * (y * y + z * z); r[0][1] = 2 * (x * y - w * z);     r[0][2] = 2 * (x * z + w * y);
  r[1][0] = 2 * (x * y + w * z);     r[1][1] = 1 - 2 * (x * x + z * z); r[1][2] = 2 * (y * z - w * x);
  r[2][0] = 2 * (x * z - w * y);     r[2][1] = 2 * (y * z + w * x);     r[2][2] = 1 - 2 * (x * x + y * y);
  return r;
}

// dL/dq (unit quaternion) given dL/dR, derived by differentiating quat_to_mat entrywise.
template <class T> inline Vec4<T> quat_to_mat_vjp(Vec4<T> q, const Mat3<T>& G) {
  const T w = q.w, x = q.x, y = q.y, z = q.z;
  Vec4<T> d;
  d.w = 2 * (-z * G[0][1] + y * G[0][2] + z * G[1][0] - x * G[1][2] - y * G[2][0] + x * G[2][1]);
  d.x = 2 * (y * G[0][1] + z * G[0][2] + y * G[1][0] - 2 * x * G[1][1] - w * G[1][2] + z * G[2][0] +
             w * G[2][1] - 2 * x * G[2][2]);
  d.y = 2 * (-2 * y * G[0][0] + x * G[0][1] + w * G[0][2] + x * G[1][0] + z * G[1][2] - w * G[2][0] +
             z * G[2][1] - 2 * y * G[2][2]);
  d.z = 2 * (-2 * z * G[0][0] - w * G[0][1] + x * G[0][2] + w * G[1][0] - 2 * z * G[1][1] + y * G[1][2] +
             x * G[2][0] + y * G[2][1]);
  return d;
}

template <class T> inline T sigmoid(T v) { return T(1) / (T(1) + std::exp(-v)); }

}  // namespace splat
