#include "banded_pose_ba.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace marionette::optimization {

using namespace marionette::core;

std::vector<double> gaussian_filter1d_nearest(const std::vector<double>& x, double sigma) {
  const int n = static_cast<int>(x.size());
  if (n == 0 || sigma <= 0.0) {
    return x;
  }
  const int radius = static_cast<int>(std::floor(4.0 * sigma + 0.5));
  if (radius <= 0) {
    return x;
  }

  std::vector<double> kernel(static_cast<size_t>(2 * radius + 1));
  double sum = 0.0;
  const double inv_2s2 = 0.5 / (sigma * sigma);
  for (int k = -radius; k <= radius; ++k) {
    const double w = std::exp(-static_cast<double>(k * k) * inv_2s2);
    kernel[static_cast<size_t>(k + radius)] = w;
    sum += w;
  }
  for (double& w : kernel) {
    w /= sum;
  }

  std::vector<double> out(static_cast<size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    double acc = 0.0;
    for (int k = -radius; k <= radius; ++k) {
      const int idx = std::clamp(i + k, 0, n - 1);
      acc += kernel[static_cast<size_t>(k + radius)] * x[static_cast<size_t>(idx)];
    }
    out[static_cast<size_t>(i)] = acc;
  }
  return out;
}

static void linear_interp_channel(std::vector<double>& ch) {
  const int n = static_cast<int>(ch.size());
  std::vector<int> valid_idx;
  valid_idx.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    if (std::isfinite(ch[static_cast<size_t>(i)])) {
      valid_idx.push_back(i);
    }
  }
  if (valid_idx.empty() || static_cast<int>(valid_idx.size()) == n) {
    return;
  }
  const int first = valid_idx.front();
  const int last = valid_idx.back();
  for (int i = 0; i < first; ++i) {
    ch[static_cast<size_t>(i)] = ch[static_cast<size_t>(first)];
  }
  for (int i = last + 1; i < n; ++i) {
    ch[static_cast<size_t>(i)] = ch[static_cast<size_t>(last)];
  }
  for (size_t k = 0; k + 1 < valid_idx.size(); ++k) {
    const int i0 = valid_idx[k];
    const int i1 = valid_idx[k + 1];
    if (i1 - i0 <= 1) continue;
    const double v0 = ch[static_cast<size_t>(i0)];
    const double v1 = ch[static_cast<size_t>(i1)];
    for (int i = i0 + 1; i < i1; ++i) {
      const double alpha = static_cast<double>(i - i0) / static_cast<double>(i1 - i0);
      ch[static_cast<size_t>(i)] = v0 + alpha * (v1 - v0);
    }
  }
}

static double median_of_5(std::array<double, 5> vals) {
  std::sort(vals.begin(), vals.end());
  return vals[2];
}

template <size_t N>
std::vector<std::array<Eigen::Vector3d, N>> robust_time_points(
    const std::vector<std::array<Eigen::Vector3d, N>>& raw, double threshold_mm, double sigma) {
  const int t_len = static_cast<int>(raw.size());
  if (t_len == 0) {
    return {};
  }

  auto filled = raw;
  std::vector<double> ch(static_cast<size_t>(t_len));
  for (size_t j = 0; j < N; ++j) {
    for (int d = 0; d < 3; ++d) {
      for (int t = 0; t < t_len; ++t) ch[static_cast<size_t>(t)] = filled[t][j][d];
      linear_interp_channel(ch);
      for (int t = 0; t < t_len; ++t) filled[t][j][d] = ch[static_cast<size_t>(t)];
    }
  }

  // Size-5 temporal median filter with nearest-edge clamping, then outlier masking.
  auto cleaned = raw;
  for (size_t j = 0; j < N; ++j) {
    for (int t = 0; t < t_len; ++t) {
      Eigen::Vector3d md;
      bool all_finite = true;
      for (int d = 0; d < 3; ++d) {
        std::array<double, 5> win{};
        for (int k = -2; k <= 2; ++k) {
          const int idx = std::clamp(t + k, 0, t_len - 1);
          const double val = filled[idx][j][d];
          if (!std::isfinite(val)) all_finite = false;
          win[static_cast<size_t>(k + 2)] = val;
        }
        md[d] = all_finite ? median_of_5(win) : nan_d();
      }
      if (all_finite && is_finite_vec3(raw[t][j]) && (raw[t][j] - md).norm() > threshold_mm) {
        cleaned[t][j] = nan_vec3();
      }
    }
  }

  // Fill again after rejecting outliers, then Gaussian smooth along time.
  for (size_t j = 0; j < N; ++j) {
    for (int d = 0; d < 3; ++d) {
      for (int t = 0; t < t_len; ++t) ch[static_cast<size_t>(t)] = cleaned[t][j][d];
      linear_interp_channel(ch);
      bool all_finite = true;
      for (double v : ch) {
        if (!std::isfinite(v)) {
          all_finite = false;
          break;
        }
      }
      if (all_finite) {
        ch = gaussian_filter1d_nearest(ch, sigma);
      }
      for (int t = 0; t < t_len; ++t) cleaned[t][j][d] = ch[static_cast<size_t>(t)];
    }
  }
  return cleaned;
}

template std::vector<std::array<Eigen::Vector3d, k_num_body_joints>>
robust_time_points<k_num_body_joints>(
    const std::vector<std::array<Eigen::Vector3d, k_num_body_joints>>&, double, double);
template std::vector<std::array<Eigen::Vector3d, k_num_extra_keypoints>>
robust_time_points<k_num_extra_keypoints>(
    const std::vector<std::array<Eigen::Vector3d, k_num_extra_keypoints>>&, double, double);

std::vector<std::array<Eigen::Vector3d, k_num_body_joints>> fill_body_joints(
    const std::vector<std::array<Eigen::Vector3d, k_num_body_joints>>& raw) {
  auto x = robust_time_points<k_num_body_joints>(raw, 75.0, 1.2);
  if (x.empty()) {
    return x;
  }

  constexpr std::array<int, 12> order = {0, 6, 3, 9, 1, 7, 4, 10, 2, 8, 5, 11};
  for (int j : order) {
    if (std::isfinite(x[0][j].x())) {
      continue;
    }
    const int opposite = (j + 6) % 12;
    if (j % 3 == 0) {
      const int near = (j % 6 == 0) ? (j + 3) : (j - 3);
      const int near_opp = (near + 6) % 12;
      for (auto& frame : x) {
        frame[j] = frame[opposite] + frame[near] - frame[near_opp];
      }
    } else {
      bool opp_finite = true;
      for (const auto& frame : x) {
        if (!is_finite_vec3(frame[opposite]) || !is_finite_vec3(frame[opposite - 1])) {
          opp_finite = false;
          break;
        }
      }
      const Eigen::Vector3d fallback(0.0, (j % 6 < 3) ? 280.0 : 390.0, 0.0);
      for (auto& frame : x) {
        const Eigen::Vector3d diff =
            opp_finite ? (frame[opposite] - frame[opposite - 1]) : fallback;
        frame[j] = frame[j - 1] + diff;
      }
    }
  }
  return x;
}

bool solve_spd_banded_lower(Eigen::MatrixXd& ab, Eigen::VectorXd& b) {
  const int kd = static_cast<int>(ab.rows()) - 1;
  const int n = static_cast<int>(ab.cols());
  if (b.size() != n || kd < 0) {
    return false;
  }

  // Banded Cholesky factorization A = L * L^T stored in-place in ab (lower band).
  for (int j = 0; j < n; ++j) {
    const double diag = ab(0, j);
    if (!std::isfinite(diag) || diag <= 1e-15) {
      return false;
    }
    const double ljj = std::sqrt(diag);
    ab(0, j) = ljj;
    const double inv_ljj = 1.0 / ljj;
    const int i_max = std::min(n - 1, j + kd);
    for (int i = j + 1; i <= i_max; ++i) {
      ab(i - j, j) *= inv_ljj;
    }
    // Rank-1 update of trailing lower band columns k in [j+1, i_max].
    for (int k = j + 1; k <= i_max; ++k) {
      const double lkj = ab(k - j, j);
      if (lkj == 0.0) continue;
      for (int i = k; i <= i_max; ++i) {
        ab(i - k, k) -= ab(i - j, j) * lkj;
      }
    }
  }

  // Forward substitution: L * y = b.
  for (int j = 0; j < n; ++j) {
    const double yj = b(j) / ab(0, j);
    b(j) = yj;
    const int i_max = std::min(n - 1, j + kd);
    for (int i = j + 1; i <= i_max; ++i) {
      b(i) -= ab(i - j, j) * yj;
    }
  }

  // Back substitution: L^T * x = y.
  for (int j = n - 1; j >= 0; --j) {
    double sum = b(j);
    const int i_max = std::min(n - 1, j + kd);
    for (int i = j + 1; i <= i_max; ++i) {
      sum -= ab(i - j, j) * b(i);
    }
    b(j) = sum / ab(0, j);
  }
  return true;
}

static double median_vector(std::vector<double> vals) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const size_t mid = vals.size() / 2;
  if (vals.size() % 2 == 1) {
    return vals[mid];
  }
  return 0.5 * (vals[mid - 1] + vals[mid]);
}

std::vector<std::array<Eigen::Vector3d, k_num_body_joints>> fit_body_banded(
    const std::vector<calibrated_camera_t>& cameras,
    const std::vector<std::vector<std::array<Eigen::Vector2d, k_num_body_joints>>>& uv_hist,
    const std::vector<std::vector<std::array<double, k_num_body_joints>>>& score_hist,
    const std::vector<std::array<Eigen::Vector3d, k_num_body_joints>>& initial_hist,
    int iterations) {
  auto x = robust_time_points<k_num_body_joints>(initial_hist, 75.0, 1.2);
  const int T = static_cast<int>(x.size());
  const int V = static_cast<int>(cameras.size());
  if (T == 0 || V == 0) {
    return x;
  }

  // Compute median bone lengths with left/right symmetric sharing.
  std::array<double, 12> length{};
  for (int b = 0; b < 12; ++b) {
    std::vector<double> lens;
    lens.reserve(static_cast<size_t>(T));
    const int ia = k_body_bones[b].first;
    const int ib = k_body_bones[b].second;
    for (int t = 0; t < T; ++t) {
      lens.push_back((x[t][ia] - x[t][ib]).norm());
    }
    length[b] = median_vector(std::move(lens));
  }
  constexpr std::array<std::pair<int, int>, 5> sym_pairs = {
      {{0, 2}, {1, 3}, {4, 6}, {5, 7}, {10, 11}}};
  for (const auto& [l, r] : sym_pairs) {
    const double avg = 0.5 * (length[l] + length[r]);
    length[l] = avg;
    length[r] = avg;
  }

  // Per-frame, per-view, per-joint weights matching fit.py.
  std::vector<std::vector<std::array<double, k_num_body_joints>>> conf(
      static_cast<size_t>(T),
      std::vector<std::array<double, k_num_body_joints>>(static_cast<size_t>(V)));
  std::vector<double> view_sums;
  view_sums.reserve(static_cast<size_t>(T * k_num_body_joints));

  for (int t = 0; t < T; ++t) {
    for (int j = 0; j < k_num_body_joints; ++j) {
      double s_sum = 0.0;
      for (int v = 0; v < V; ++v) {
        const double sc = std::isfinite(score_hist[t][v][j]) ? score_hist[t][v][j] : 0.0;
        const bool active = (sc > 0.2) && is_finite_vec2(uv_hist[t][v][j]);
        double c = 0.0;
        if (active) {
          const double clamped = std::clamp(sc / 0.65, 0.3, 1.4);
          c = std::pow(clamped, 1.5);
        }
        conf[t][v][j] = c;
        s_sum += c;
      }
      view_sums.push_back(s_sum);
    }
  }

  const double strength = std::max(2.0, median_vector(std::move(view_sums)));
  const double accel = strength * 1.3;
  constexpr std::array<double, 12> base_bone_w = {0.50, 0.50, 0.50, 0.50, 0.50, 0.50,
                                                  0.50, 0.50, 0.32, 0.32, 0.16, 0.16};

  const int width = k_num_body_joints * 3;  // 36
  const int N = T * width;
  const int kd = 2 * width;  // 72

  // Build temporal second-difference penalty matrix P_t = accel * D^T D (T x T).
  Eigen::MatrixXd penalty = Eigen::MatrixXd::Zero(T, T);
  for (int r = 0; r < T - 2; ++r) {
    penalty(r, r) += accel * 1.0;
    penalty(r, r + 1) += accel * -2.0;
    penalty(r, r + 2) += accel * 1.0;
    penalty(r + 1, r) += accel * -2.0;
    penalty(r + 1, r + 1) += accel * 4.0;
    penalty(r + 1, r + 2) += accel * -2.0;
    penalty(r + 2, r) += accel * 1.0;
    penalty(r + 2, r + 1) += accel * -2.0;
    penalty(r + 2, r + 2) += accel * 1.0;
  }

  // Precompute static banded base matrix: temporal acceleration + 0.001 ridge.
  Eigen::MatrixXd base_ab = Eigen::MatrixXd::Zero(kd + 1, N);
  for (int offset = 0; offset <= 2; ++offset) {
    const int band_row = offset * width;
    for (int t = 0; t + offset < T; ++t) {
      const double val = penalty(t + offset, t);
      for (int c = 0; c < width; ++c) {
        base_ab(band_row, t * width + c) += val;
      }
    }
  }
  base_ab.row(0).array() += 0.001;

  Eigen::MatrixXd h(kd + 1, N);
  Eigen::VectorXd g(N);

  for (int step = 0; step < iterations; ++step) {
    const double cauchy_scale = (step < 2) ? 55.0 : 32.0;
    const double inv_scale2 = 1.0 / (cauchy_scale * cauchy_scale);

    h = base_ab;
    g.setZero();

    // 1. Multi-view image reprojection normal equations (3x3 block diagonal per (t, j)).
    for (int t = 0; t < T; ++t) {
      for (int j = 0; j < k_num_body_joints; ++j) {
        Eigen::Matrix3d H_tj = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g_tj = Eigen::Vector3d::Zero();
        const Eigen::Vector3d& pt = x[t][j];

        for (int v = 0; v < V; ++v) {
          const double c = conf[t][v][j];
          if (c <= 0.0) continue;
          const auto& cam = cameras[v];
          const Eigen::Vector3d y = cam.P.leftCols<3>() * pt + cam.P.col(3);
          const double z = std::max(100.0, y.z());
          const Eigen::Vector2d pix(y.x() / z, y.y() / z);
          const double fx = cam.K(0, 0);
          const Eigen::Vector2d err = (pix - uv_hist[t][v][j]) * (z / fx);

          Eigen::Matrix<double, 2, 3> J;
          J.row(0) = (cam.P.row(0).head<3>() - pix.x() * cam.P.row(2).head<3>()) / fx;
          J.row(1) = (cam.P.row(1).head<3>() - pix.y() * cam.P.row(2).head<3>()) / fx;

          const double w = c / (1.0 + err.squaredNorm() * inv_scale2);
          H_tj.noalias() += w * (J.transpose() * J);
          g_tj.noalias() += w * (J.transpose() * err);
        }

        const int col0 = t * width + j * 3;
        for (int c = 0; c < 3; ++c) {
          for (int r = c; r < 3; ++r) {
            h(r - c, col0 + c) += H_tj(r, c);
          }
          g(col0 + c) += g_tj(c);
        }
      }
    }

    // 2. Bone-length constraints (couples joints within the same frame t).
    for (int t = 0; t < T; ++t) {
      for (int b = 0; b < 12; ++b) {
        const int ia = k_body_bones[b].first;
        const int ib = k_body_bones[b].second;
        const Eigen::Vector3d v = x[t][ia] - x[t][ib];
        const double dist = v.norm();
        const Eigen::Vector3d u = v / std::max(1.0, dist);
        const double res = dist - length[b];
        const double w = base_bone_w[b] * strength;

        const std::array<int, 6> cols = {
            t * width + ia * 3 + 0, t * width + ia * 3 + 1, t * width + ia * 3 + 2,
            t * width + ib * 3 + 0, t * width + ib * 3 + 1, t * width + ib * 3 + 2,
        };
        const std::array<double, 6> jac = {u.x(), u.y(), u.z(), -u.x(), -u.y(), -u.z()};

        for (int r = 0; r < 6; ++r) {
          const double wr = w * jac[r];
          g(cols[r]) += wr * res;
          for (int c = 0; c <= r; ++c) {
            const int ci = cols[r];
            const int cj = cols[c];
            const int hi = std::max(ci, cj);
            const int lo = std::min(ci, cj);
            h(hi - lo, lo) += wr * jac[c];
          }
        }
      }
    }

    // 3. Temporal acceleration gradient: g += (penalty @ x_flat).
    for (int t = 0; t < T; ++t) {
      for (int s = std::max(0, t - 2); s <= std::min(T - 1, t + 2); ++s) {
        const double p_ts = penalty(t, s);
        if (p_ts == 0.0) continue;
        for (int j = 0; j < k_num_body_joints; ++j) {
          const int col0 = t * width + j * 3;
          g(col0 + 0) += p_ts * x[s][j].x();
          g(col0 + 1) += p_ts * x[s][j].y();
          g(col0 + 2) += p_ts * x[s][j].z();
        }
      }
    }

    if (!solve_spd_banded_lower(h, g)) {
      break;
    }

    for (int t = 0; t < T; ++t) {
      for (int j = 0; j < k_num_body_joints; ++j) {
        const int col0 = t * width + j * 3;
        x[t][j].x() -= g(col0 + 0);
        x[t][j].y() -= g(col0 + 1);
        x[t][j].z() -= g(col0 + 2);
      }
    }
  }

  return x;
}

void ground_protector::reset() {
  has_anchor_ = {false, false};
  past_.clear();
}

void ground_protector::apply(std::vector<std::array<Eigen::Vector3d, k_num_body_joints>>& x,
                             size_t start, size_t stop) {
  const size_t T = x.size();
  if (T == 0) return;

  if (start > 0 && !past_.empty()) {
    const size_t avail = std::min(start, past_.size());
    for (size_t k = 0; k < avail; ++k) {
      const auto& p = past_[past_.size() - avail + k];
      const size_t dst = start - avail + k;
      x[dst][4] = p[0];
      x[dst][5] = p[1];
      x[dst][10] = p[2];
      x[dst][11] = p[3];
    }
  }

  constexpr std::array<int, 2> foot_joints = {5, 11};
  for (size_t t = start; t < T; ++t) {
    for (int side = 0; side < 2; ++side) {
      const int j = foot_joints[side];
      Eigen::Vector3d& hip = x[t][j - 2];
      Eigen::Vector3d& knee = x[t][j - 1];
      Eigen::Vector3d& foot = x[t][j];

      bool active = has_anchor_[side];
      std::array<Eigen::Vector3d, 3> anchor = anchors_[side];
      const double speed = (t > 0) ? (foot - x[t - 1][j]).norm() : 100.0;

      if (active && (foot.y() < -135.0 || (foot - anchor[2]).norm() > 140.0)) {
        active = false;
      }
      if (foot.y() > -120.0 && foot.y() < -78.0 && speed < 14.0) {
        active = true;
        anchor = {hip, knee, foot};
      }
      if (active) {
        const double weight = std::clamp((foot.y() + 84.0) / 27.0, 0.0, 1.0);
        const Eigen::Vector3d guide = anchor[1] + 0.5 * (hip - anchor[0]);
        foot += weight * (anchor[2] - foot);
        knee += 0.82 * weight * (guide - knee);
      }
      foot.y() = std::min(foot.y(), -75.0);
      if (t < stop) {
        has_anchor_[side] = active;
        anchors_[side] = anchor;
      }
    }
  }

  const size_t keep = std::min(stop, T);
  past_.resize(keep);
  for (size_t t = 0; t < keep; ++t) {
    past_[t] = {x[t][4], x[t][5], x[t][10], x[t][11]};
  }
}

}  // namespace marionette::optimization
