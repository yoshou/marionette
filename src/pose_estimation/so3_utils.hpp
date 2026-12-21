#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <vector>

namespace marionette::pose_estimation {

inline const Eigen::Vector3d k_axis_x(1.0, 0.0, 0.0);
inline const Eigen::Vector3d k_axis_y(0.0, 1.0, 0.0);
inline const Eigen::Vector3d k_axis_z(0.0, 0.0, 1.0);

inline Eigen::Vector3d unit_vec(const Eigen::Vector3d& v) { return v / std::max(1e-9, v.norm()); }

inline Eigen::Vector3d perp_vec(const Eigen::Vector3d& x, const Eigen::Vector3d& axis) {
  return x - x.dot(axis) * axis;
}

inline Eigen::Matrix3d make_basis(const Eigen::Vector3d& x_in, const Eigen::Vector3d& y_in) {
  const Eigen::Vector3d x = unit_vec(x_in);
  const Eigen::Vector3d z = unit_vec(x.cross(y_in));
  Eigen::Matrix3d m;
  m.col(0) = x;
  m.col(1) = z.cross(x);
  m.col(2) = z;
  return m;
}

// Rodrigues exponential map SO(3): rotation vector -> 3x3 rotation matrix.
inline Eigen::Matrix3d exp_so3(const Eigen::Vector3d& w) {
  const double theta = w.norm();
  if (theta < 1e-12) {
    Eigen::Matrix3d K;
    K << 0.0, -w.z(), w.y(), w.z(), 0.0, -w.x(), -w.y(), w.x(), 0.0;
    return Eigen::Matrix3d::Identity() + K + 0.5 * K * K;
  }
  const Eigen::Vector3d u = w / theta;
  Eigen::Matrix3d K;
  K << 0.0, -u.z(), u.y(), u.z(), 0.0, -u.x(), -u.y(), u.x(), 0.0;
  return Eigen::Matrix3d::Identity() + std::sin(theta) * K + (1.0 - std::cos(theta)) * (K * K);
}

// SO(3) logarithm map: 3x3 rotation matrix -> rotation vector (matching SciPy Rotation.as_rotvec).
inline Eigen::Vector3d log_so3(const Eigen::Matrix3d& R) {
  const Eigen::Quaterniond q(R);
  const double w_abs = std::clamp(std::abs(q.w()), 0.0, 1.0);
  Eigen::Vector3d v = (q.w() < 0.0) ? Eigen::Vector3d(-q.vec()) : Eigen::Vector3d(q.vec());
  const double v_norm = v.norm();
  if (v_norm < 1e-12) {
    return 2.0 * v;
  }
  const double angle = 2.0 * std::atan2(v_norm, w_abs);
  return (angle / v_norm) * v;
}

inline Eigen::Matrix3d axis_angle_rot(const Eigen::Vector3d& axis, double angle_rad) {
  return exp_so3(axis * angle_rad);
}

// Minimal rotation mapping vector `a` onto vector `b`.
inline Eigen::Matrix3d arc_rot(const Eigen::Vector3d& a_in, const Eigen::Vector3d& b_in) {
  const Eigen::Vector3d a = unit_vec(a_in);
  const Eigen::Vector3d b = unit_vec(b_in);
  const Eigen::Vector3d c = a.cross(b);
  const double cn = c.norm();
  const double d = a.dot(b);
  if (cn < 1e-12) {
    if (d >= 0.0) {
      return Eigen::Matrix3d::Identity();
    }
    // 180-degree rotation around any axis perpendicular to a.
    Eigen::Vector3d orth = (std::abs(a.x()) < 0.9) ? k_axis_x : k_axis_y;
    orth = unit_vec(orth.cross(a));
    return exp_so3(orth * M_PI);
  }
  return exp_so3((c / cn) * std::atan2(cn, d));
}

inline double angle_between_rad(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  return std::acos(std::clamp(unit_vec(a).dot(unit_vec(b)), -1.0, 1.0));
}

inline double wrap_angle(double a) { return std::atan2(std::sin(a), std::cos(a)); }

inline double smoothstep_response(double speed, double low, double high) {
  const double x = std::clamp((speed - low) / (high - low), 0.0, 1.0);
  return x * x * (3.0 - 2.0 * x);
}

// Matches numpy.gradient(x, axis=0) for 1D sequence of 3D vectors.
inline std::vector<Eigen::Vector3d> gradient_1d(const std::vector<Eigen::Vector3d>& x) {
  const size_t n = x.size();
  std::vector<Eigen::Vector3d> g(n, Eigen::Vector3d::Zero());
  if (n < 2) {
    return g;
  }
  g[0] = x[1] - x[0];
  g[n - 1] = x[n - 1] - x[n - 2];
  for (size_t i = 1; i + 1 < n; ++i) {
    g[i] = 0.5 * (x[i + 1] - x[i - 1]);
  }
  return g;
}

// Matches scipy.ndimage.label(mask) for 1D boolean masks: returns contiguous runs [start, end).
inline std::vector<std::pair<int, int>> label_runs_1d(const std::vector<bool>& mask) {
  std::vector<std::pair<int, int>> runs;
  const int n = static_cast<int>(mask.size());
  int i = 0;
  while (i < n) {
    if (!mask[static_cast<size_t>(i)]) {
      ++i;
      continue;
    }
    const int start = i;
    while (i < n && mask[static_cast<size_t>(i)]) {
      ++i;
    }
    runs.emplace_back(start, i);
  }
  return runs;
}

inline double median_of(std::vector<double> vals) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const size_t mid = vals.size() / 2;
  return (vals.size() % 2 == 1) ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
}

inline Eigen::Vector3d median_vec3(const std::vector<Eigen::Vector3d>& pts) {
  if (pts.empty()) return Eigen::Vector3d::Zero();
  std::vector<double> xs(pts.size()), ys(pts.size()), zs(pts.size());
  for (size_t i = 0; i < pts.size(); ++i) {
    xs[i] = pts[i].x();
    ys[i] = pts[i].y();
    zs[i] = pts[i].z();
  }
  return Eigen::Vector3d(median_of(std::move(xs)), median_of(std::move(ys)),
                         median_of(std::move(zs)));
}

inline double percentile_linear(std::vector<double> vals, double q_pct) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const double pos = (q_pct / 100.0) * static_cast<double>(vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(vals.size() - 1, lo + 1);
  const double frac = pos - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

inline double ptp_xz_norm(const std::vector<Eigen::Vector3d>& pts, int start, int end) {
  double min_x = pts[start].x(), max_x = pts[start].x();
  double min_z = pts[start].z(), max_z = pts[start].z();
  for (int i = start + 1; i < end; ++i) {
    min_x = std::min(min_x, pts[i].x());
    max_x = std::max(max_x, pts[i].x());
    min_z = std::min(min_z, pts[i].z());
    max_z = std::max(max_z, pts[i].z());
  }
  return std::hypot(max_x - min_x, max_z - min_z);
}

inline double ptp_xyz_norm(const std::vector<Eigen::Vector3d>& pts, int start, int end) {
  Eigen::Vector3d lo = pts[start];
  Eigen::Vector3d hi = pts[start];
  for (int i = start + 1; i < end; ++i) {
    lo = lo.cwiseMin(pts[i]);
    hi = hi.cwiseMax(pts[i]);
  }
  return (hi - lo).norm();
}

}  // namespace marionette::pose_estimation
