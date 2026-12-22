#include "humanoid_retargeter.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <set>

#include "so3_utils.hpp"

namespace marionette::pose_estimation {

using namespace marionette::core;
using namespace marionette::optimization;

namespace {

template <typename T>
void append_history_deque(std::deque<T>& dq, const T& val) {
  if (dq.empty()) {
    for (int i = 0; i < 4; ++i) dq.push_back(val);
  } else {
    dq.push_back(val);
    while (static_cast<int>(dq.size()) > k_history_len) {
      dq.pop_front();
    }
  }
}

std::vector<Eigen::Vector3d> filt_vec3(const std::vector<Eigen::Vector3d>& x, double sigma) {
  const size_t n = x.size();
  std::vector<Eigen::Vector3d> out(n, Eigen::Vector3d::Zero());
  std::vector<double> ch(n);
  for (int d = 0; d < 3; ++d) {
    for (size_t i = 0; i < n; ++i) ch[i] = x[i][d];
    auto sm = gaussian_filter1d_nearest(ch, sigma);
    for (size_t i = 0; i < n; ++i) out[i][d] = sm[i];
  }
  return out;
}

Eigen::Matrix3d compute_facing(const std::vector<std::array<Eigen::Vector3d, 12>>& b_canon) {
  std::vector<Eigen::Vector3d> sides;
  sides.reserve(b_canon.size());
  for (const auto& f : b_canon) {
    sides.push_back(unit_vec(f[6] - f[0]) + unit_vec(f[9] - f[3]));
  }
  const Eigen::Vector3d side = median_vec3(sides);
  return axis_angle_rot(k_axis_y, std::atan2(side.z(), side.x()));
}

// Compute node world position relative to hips (hips at origin).
Eigen::Vector3d node_position_rel_hips(const vrm_rig& rig,
                                       const std::map<int, std::vector<Eigen::Matrix3d>>& world,
                                       int k, size_t t) {
  if (k == rig.idx().hips) {
    return Eigen::Vector3d::Zero();
  }
  const auto& parents = rig.parents();
  const int p = parents[static_cast<size_t>(k)];
  if (p < 0) return Eigen::Vector3d::Zero();
  const Eigen::Vector3d p_pos = node_position_rel_hips(rig, world, p, t);
  int anc = p;
  auto it = world.end();
  while (anc >= 0) {
    it = world.find(anc);
    if (it != world.end()) break;
    anc = parents[static_cast<size_t>(anc)];
  }
  const Eigen::Matrix3d p_rot = (it != world.end()) ? it->second[t] : Eigen::Matrix3d::Identity();
  return p_pos + p_rot * rig.bind()[static_cast<size_t>(k)];
}

Eigen::Matrix3d skew_from_vec(const Eigen::Vector3d& v) {
  // Matches np.cross(np.eye(3), v).T -> col j = e_j x v.
  Eigen::Matrix3d J;
  J.col(0) = k_axis_x.cross(v);
  J.col(1) = k_axis_y.cross(v);
  J.col(2) = k_axis_z.cross(v);
  return J;
}

// Compact 21-point extra layout: [face(0..4), l_foot(5..7), r_foot(8..10), l_hand(11..15),
// r_hand(16..20)].
using compact_extra_t = std::array<Eigen::Vector3d, 21>;

std::map<int, std::vector<Eigen::Matrix3d>> solve_torso(
    const vrm_rig& rig, const std::vector<std::array<Eigen::Vector3d, 12>>& b,
    const std::vector<compact_extra_t>& e) {
  const size_t T = b.size();
  const auto& idx = rig.idx();
  std::map<int, std::vector<Eigen::Matrix3d>> rot;

  rot[idx.hips].resize(T);
  for (int nid : idx.spine_chain) rot[nid].resize(T);
  for (int nid : idx.neck_head_chain) rot[nid].resize(T);

  const size_t n_spine = idx.spine_chain.size();
  std::vector<double> spine_fracs(n_spine);
  if (n_spine == 4) {
    spine_fracs = {0.18, 0.45, 0.74, 1.0};
  } else {
    for (size_t i = 0; i < n_spine; ++i) {
      spine_fracs[i] = static_cast<double>(i + 1) / static_cast<double>(n_spine);
    }
  }

  const size_t n_neck = idx.neck_head_chain.size();
  std::vector<double> neck_fracs(n_neck);
  if (n_neck == 3) {
    neck_fracs = {0.32, 0.58, 1.0};
  } else {
    for (size_t i = 0; i < n_neck; ++i) {
      neck_fracs[i] = static_cast<double>(i + 1) / static_cast<double>(n_neck);
    }
  }

  for (size_t t = 0; t < T; ++t) {
    const Eigen::Vector3d up = unit_vec(0.5 * (b[t][0] + b[t][6]) - 0.5 * (b[t][3] + b[t][9]));
    const Eigen::Vector3d right = unit_vec(b[t][6] - b[t][0]);
    const Eigen::Vector3d pelvis = unit_vec(b[t][9] - b[t][3]);
    const Eigen::Matrix3d hip =
        make_basis(0.86 * pelvis + 0.14 * right, 0.72 * k_axis_y + 0.28 * up);
    const Eigen::Matrix3d chest = make_basis(right, up);
    const Eigen::Vector3d spine = log_so3(hip.transpose() * chest);

    rot[idx.hips][t] = hip;
    for (size_t i = 0; i < n_spine; ++i) {
      const int nid = idx.spine_chain[i];
      Eigen::Matrix3d rk = hip * exp_so3(spine * spine_fracs[i]);
      if (i + 1 < n_spine) {
        const Eigen::Vector3d turn = log_so3(arc_rot(rk.col(1), up));
        rk = exp_so3(0.88 * turn) * rk;
      }
      rot[nid][t] = rk;
    }

    const Eigen::Vector3d fx = unit_vec(0.8 * (e[t][4] - e[t][3]) + 0.2 * (e[t][2] - e[t][1]));
    const Eigen::Vector3d front = e[t][0] - 0.5 * (e[t][3] + e[t][4]);
    const Eigen::Matrix3d head =
        make_basis(fx, fx.cross(unit_vec(front))) * axis_angle_rot(k_axis_x, 0.11);
    Eigen::Vector3d neck = log_so3(chest.transpose() * head);
    neck.x() = std::clamp(neck.x(), -0.87, 0.85);
    neck.y() = std::clamp(neck.y(), -1.25, 1.25);
    neck.z() = std::clamp(neck.z(), -0.62, 0.62);
    for (size_t i = 0; i < n_neck; ++i) {
      rot[idx.neck_head_chain[i]][t] = chest * exp_so3(neck * neck_fracs[i]);
    }
  }
  return rot;
}

void solve_arms(const vrm_rig& rig, const std::vector<std::array<Eigen::Vector3d, 12>>& b,
                const std::vector<compact_extra_t>& e,
                std::map<int, std::vector<Eigen::Matrix3d>>& world,
                std::vector<std::vector<Eigen::Matrix3d>>& local) {
  const size_t T = b.size();
  const auto& idx = rig.idx();
  const auto& bind = rig.bind();
  const int chest_id = idx.spine_chain.back();

  for (int side = 0; side < 2; ++side) {
    const int sh_id = idx.shoulder[side];
    const int ua_id = idx.upper_arm[side];
    const int la_id = idx.lower_arm[side];
    const int ha_id = idx.hand[side];
    if (sh_id < 0 || ua_id < 0 || la_id < 0 || ha_id < 0) continue;

    world[sh_id].resize(T);
    world[ua_id].resize(T);
    world[la_id].resize(T);
    world[ha_id].resize(T);

    const int j = (side == 0) ? 0 : 6;
    const double sgn = (side == 0) ? -1.0 : 1.0;
    const Eigen::Vector3d rest_upper = bind[static_cast<size_t>(la_id)];
    const Eigen::Vector3d rest_fore = bind[static_cast<size_t>(ha_id)];

    for (size_t t = 0; t < T; ++t) {
      const Eigen::Vector3d upper = unit_vec(b[t][j + 1] - b[t][j]);
      const Eigen::Vector3d fore = unit_vec(b[t][j + 2] - b[t][j + 1]);
      const Eigen::Matrix3d& chest = world[chest_id][t];

      const Eigen::Vector3d upper_local = chest.transpose() * upper;
      const double lift = std::clamp((upper_local.y() + 0.4) * 0.32, 0.0, 0.45);
      world[sh_id][t] = chest * axis_angle_rot(k_axis_z, lift * sgn);

      const Eigen::Matrix3d swing = arc_rot(chest * unit_vec(rest_upper), upper) * chest;
      const Eigen::Vector3d flex = unit_vec(perp_vec(swing * (-k_axis_z), upper));
      const Eigen::Vector3d bend = perp_vec(fore, upper);
      double theta = std::atan2(flex.cross(bend).dot(upper), flex.dot(bend));
      theta = std::clamp(theta, -1.7, 1.7) * std::clamp(bend.norm() / 0.42, 0.0, 1.0);
      world[ua_id][t] = axis_angle_rot(upper, theta) * swing;

      const Eigen::Matrix3d& r0 = world[ua_id][t];
      const Eigen::Matrix3d r1 = arc_rot(r0 * rest_fore, fore) * r0;

      const int h_off = 11 + 5 * side;
      Eigen::Vector3d finger = e[t][h_off + 3] - e[t][h_off + 1];
      const Eigen::Vector3d thumbside = unit_vec(perp_vec(r1 * k_axis_z, fore));
      finger = perp_vec(finger, fore);
      const double theta_f = std::atan2(thumbside.cross(finger).dot(fore), thumbside.dot(finger));
      const double strength = std::clamp((finger.norm() - 0.02) / 0.045, 0.0, 1.0);
      const double roll = std::clamp(theta_f, -1.4, 1.4) * strength * 0.72;
      world[la_id][t] = axis_angle_rot(fore, roll * 0.52) * r1;

      const Eigen::Vector3d palm =
          (e[t][h_off + 1] + e[t][h_off + 2] + e[t][h_off + 3]) / 3.0 - e[t][h_off];
      const double amount = std::clamp((palm.norm() - 0.025) / 0.045, 0.0, 1.0);
      Eigen::Vector3d tilt = log_so3(arc_rot(fore, unit_vec(palm)));
      tilt *= std::min(0.7, 0.42 / std::max(tilt.norm(), 0.001)) * amount;
      world[ha_id][t] = exp_so3(tilt) * axis_angle_rot(fore, roll) * r1;

      // Default soft finger display curl (overwritten by transfer_hands).
      constexpr std::array<double, 3> curls = {0.12, 0.19, 0.10};
      for (int fi = 0; fi < 4; ++fi) {
        for (int dj = 0; dj < 3; ++dj) {
          const int nid = idx.fingers[side][fi + 1][dj];
          if (nid >= 0) {
            local[t][static_cast<size_t>(nid)] =
                axis_angle_rot(k_axis_z, -sgn * curls[dj] * (1.0 + fi * 0.25));
          }
        }
      }
    }
  }
}

void toe_support(const std::vector<Eigen::Vector3d>& toe, const std::vector<Eigen::Vector3d>& vec,
                 const std::vector<Eigen::Vector3d>& ankle, const std::vector<double>& speed,
                 const std::vector<bool>& valid, std::vector<bool>& flat_out,
                 std::vector<bool>& pivot_out) {
  const size_t T = toe.size();
  const auto filtered = filt_vec3(toe, 1.8);
  const auto toe_grad = gradient_1d(filtered);

  flat_out.assign(T, false);
  pivot_out.assign(T, false);
  std::vector<bool> raised(T, false), rolling(T, false), combined(T, false);

  for (size_t t = 0; t < T; ++t) {
    const double toe_spd = toe_grad[t].norm() * k_fps;
    const bool low = toe[t].y() < 0.065;
    const double h = ankle[t].y();
    flat_out[t] = low && (toe_spd < 0.45) && (h < 0.095) && (speed[t] < 0.28);
    const bool possible = low && (toe_spd < 0.30) && (h < 0.23) && (speed[t] < 0.60);
    raised[t] = possible && (h > 0.12) && (vec[t].y() < -0.02);
    rolling[t] = possible && (h > 0.10) && (vec[t].y() < -0.045);
    combined[t] = raised[t] || rolling[t];
  }

  for (const auto& [r0, r1] : label_runs_1d(combined)) {
    int seed_cnt = 0;
    for (int t = r0; t < r1; ++t) {
      if (raised[static_cast<size_t>(t)] && (valid.empty() || valid[static_cast<size_t>(t)])) {
        ++seed_cnt;
      }
    }
    if (seed_cnt >= 4) {
      if (ptp_xz_norm(filtered, r0, r1) <= 0.08) {
        for (int t = r0; t < r1; ++t) pivot_out[static_cast<size_t>(t)] = true;
      }
    }
  }

  bool any_pivot = false;
  for (bool p : pivot_out) {
    if (p) {
      any_pivot = true;
      break;
    }
  }
  if (any_pivot) {
    std::vector<bool> inv(T);
    for (size_t t = 0; t < T; ++t) inv[t] = !pivot_out[t];
    for (const auto& [g0, g1] : label_runs_1d(inv)) {
      if (g1 - g0 <= 5) {
        const int s0 = std::max(0, g0 - 1);
        const int s1 = std::min(static_cast<int>(T), g1 + 1);
        if (ptp_xyz_norm(ankle, s0, s1) < 0.015) {
          for (int t = g0; t < g1; ++t) pivot_out[static_cast<size_t>(t)] = true;
        }
      }
    }
  }
}

struct support_result_t {
  std::vector<double> height;
  std::vector<double> yaw;
  std::vector<double> pitch;
  std::vector<std::pair<int, int>> runs;
  std::vector<bool> lock;
  std::vector<bool> pivot;
};

support_result_t compute_support(const std::vector<compact_extra_t>& e, int side, double floor_y,
                                 const std::vector<Eigen::Vector3d>& ankle_in,
                                 const std::vector<Eigen::Vector3d>& knee_in,
                                 const std::vector<bool>& weak_in,
                                 const std::vector<bool>& valid_toes) {
  const size_t T = e.size();
  support_result_t res;
  res.height.resize(T);
  res.yaw.resize(T);
  res.pitch.resize(T);
  res.lock.assign(T, false);
  res.pivot.assign(T, false);

  std::vector<Eigen::Vector3d> toe(T), heel(T), vec(T);
  for (size_t t = 0; t < T; ++t) {
    const int off = 5 + 3 * side;
    toe[t] = 0.55 * e[t][off] + 0.45 * e[t][off + 1];
    heel[t] = e[t][off + 2];
    vec[t] = toe[t] - heel[t];
    res.yaw[t] = std::clamp(std::atan2(-vec[t].x(), -vec[t].z()), -1.35, 1.35);
    res.pitch[t] =
        std::clamp(std::atan2(vec[t].y(), std::hypot(vec[t].x(), vec[t].z())) + 0.035, -1.25, 0.65);
    res.height[t] = std::min(toe[t].y(), heel[t].y()) - floor_y;
  }

  const auto heel_g = gradient_1d(heel);
  const auto toe_g = gradient_1d(toe);
  const auto ankle = filt_vec3(ankle_in, 1.2);
  const auto ankle_g = gradient_1d(ankle);
  std::vector<double> ankle_spd(T);
  std::vector<bool> plant(T, false);
  std::vector<bool> slow(T, false);

  for (size_t t = 0; t < T; ++t) {
    const double spd = std::max(heel_g[t].norm(), toe_g[t].norm()) * k_fps;
    ankle_spd[t] = ankle_g[t].norm() * k_fps;
    slow[t] = ankle_spd[t] < 0.18;
    plant[t] =
        (res.height[t] < 0.042 && spd < 0.29 && std::abs(res.pitch[t]) < 0.42) ||
        (slow[t] && ankle[t].y() < 0.119 && res.height[t] < 0.08 && std::abs(res.pitch[t]) < 0.32);
  }

  std::vector<bool> flat;
  toe_support(toe, vec, ankle, ankle_spd, valid_toes, flat, res.pivot);
  for (size_t t = 0; t < T; ++t) {
    plant[t] = (plant[t] || flat[t]) && (ankle[t].y() < 0.15) && !res.pivot[t];
  }

  if (!weak_in.empty()) {
    const auto knee_f = filt_vec3(knee_in, 1.2);
    const auto knee_g = gradient_1d(knee_f);
    std::vector<bool> combined(T, false);
    for (size_t t = 0; t < T; ++t) {
      const bool still = (knee_g[t].norm() * k_fps) < 0.10;
      const bool hold =
          still && (ankle[t].y() < 0.105) && (slow[t] || (weak_in[t] && ankle_spd[t] < 0.4));
      combined[t] = plant[t] || (hold && !res.pivot[t]);
    }
    for (const auto& [r0, r1] : label_runs_1d(combined)) {
      std::vector<Eigen::Vector3d> planted_ankles;
      for (int t = r0; t < r1; ++t) {
        if (plant[static_cast<size_t>(t)]) planted_ankles.push_back(ankle[static_cast<size_t>(t)]);
      }
      if (!planted_ankles.empty()) {
        const Eigen::Vector3d anchor = median_vec3(planted_ankles);
        for (int t = r0; t < r1; ++t) {
          if ((ankle[static_cast<size_t>(t)] - anchor).norm() < 0.09) {
            plant[static_cast<size_t>(t)] = true;
          }
        }
      }
    }
  }

  for (size_t t = 0; t < T; ++t) {
    if ((ankle[t].y() - heel[t].y()) > 0.115 && plant[t]) {
      const Eigen::Vector3d fwd = toe[t] - ankle[t];
      res.yaw[t] = std::clamp(std::atan2(-fwd.x(), -fwd.z()), -1.35, 1.35);
    }
  }

  // Bridge short gaps in plant.
  std::vector<bool> not_plant(T);
  for (size_t t = 0; t < T; ++t) not_plant[t] = !plant[t];
  for (const auto& [g0, g1] : label_runs_1d(not_plant)) {
    if (g1 - g0 > 5) continue;
    bool has_piv = false;
    double max_spd = 0.0;
    for (int t = g0; t < g1; ++t) {
      if (res.pivot[static_cast<size_t>(t)]) has_piv = true;
      max_spd = std::max(max_spd, ankle_spd[static_cast<size_t>(t)]);
    }
    if (has_piv || max_spd > 0.43) continue;
    const int s0 = std::max(0, g0 - 1);
    const int s1 = std::min(static_cast<int>(T), g1 + 1);
    double max_y = -1e30;
    for (int t = s0; t < s1; ++t) max_y = std::max(max_y, ankle[static_cast<size_t>(t)].y());
    if (max_y < 0.122 && ptp_xyz_norm(ankle, s0, s1) < 0.044) {
      for (int t = g0; t < g1; ++t) plant[static_cast<size_t>(t)] = true;
    }
  }

  for (const auto& [r0, r1] : label_runs_1d(plant)) {
    if (r1 - r0 >= 4) {
      for (int t = r0; t < r1; ++t) res.lock[static_cast<size_t>(t)] = true;
    }
  }

  std::vector<bool> lock_or_piv(T);
  for (size_t t = 0; t < T; ++t) lock_or_piv[t] = res.lock[t] || res.pivot[t];
  res.runs = label_runs_1d(lock_or_piv);

  for (size_t t = 0; t < T; ++t) {
    double w = std::clamp((res.height[t] + 0.003) / 0.075, 0.0, 1.0);
    if (res.pivot[t]) {
      w = std::clamp((ankle[t].y() - 0.10) / 0.04, 0.0, 1.0);
    }
    res.pitch[t] *= w;
  }
  return res;
}

std::vector<double> foot_heading_full(const std::vector<Eigen::Vector3d>& heel,
                                      const std::vector<Eigen::Vector3d>& toes,
                                      const std::vector<Eigen::Matrix3d>& hip) {
  const size_t T = heel.size();
  std::vector<double> facing(T);
  for (size_t t = 0; t < T; ++t) {
    const Eigen::Vector3d fwd = -hip[t].col(2);
    facing[t] = std::atan2(-fwd.x(), -fwd.z());
    if (t > 0) {
      facing[t] = facing[t - 1] + wrap_angle(facing[t] - facing[t - 1]);
    }
  }

  std::vector<int> valid_t;
  std::vector<double> valid_delta;
  for (size_t t = 0; t < T; ++t) {
    const Eigen::Vector3d v = toes[t] - heel[t];
    const double ang = std::atan2(-v.x(), -v.z());
    const double d = wrap_angle(ang - facing[t]);
    if (std::hypot(v.x(), v.z()) > 0.055 && std::abs(d) < 1.55) {
      valid_t.push_back(static_cast<int>(t));
      valid_delta.push_back(d);
    }
  }

  std::vector<double> out = facing;
  if (valid_t.empty()) return out;

  for (size_t t = 0; t < T; ++t) {
    double rel = 0.0;
    const int ti = static_cast<int>(t);
    if (ti <= valid_t.front()) {
      rel = valid_delta.front();
    } else if (ti >= valid_t.back()) {
      rel = valid_delta.back();
    } else {
      auto it = std::lower_bound(valid_t.begin(), valid_t.end(), ti);
      const size_t idx1 = static_cast<size_t>(std::distance(valid_t.begin(), it));
      if (valid_t[idx1] == ti) {
        rel = valid_delta[idx1];
      } else {
        const size_t idx0 = idx1 - 1;
        const double alpha = static_cast<double>(ti - valid_t[idx0]) /
                             static_cast<double>(valid_t[idx1] - valid_t[idx0]);
        rel = valid_delta[idx0] + alpha * (valid_delta[idx1] - valid_delta[idx0]);
      }
    }
    out[t] = facing[t] + rel;
  }
  return out;
}

Eigen::Vector3d fit_pelvis_single(const Eigen::Vector3d& pelvis,
                                  const std::array<Eigen::Vector3d, 2>& offsets,
                                  const std::array<Eigen::Vector3d, 2>& ankles,
                                  const Eigen::Vector2d& reach) {
  Eigen::Matrix<double, 2, 3> jac;
  Eigen::Vector2d residual;
  for (int s = 0; s < 2; ++s) {
    const Eigen::Vector3d v = pelvis + offsets[s] - ankles[s];
    jac.row(s) = unit_vec(v).transpose();
    residual(s) = reach(s) - v.norm();
  }
  const Eigen::Matrix2d lhs = jac * jac.transpose() + 0.025 * Eigen::Matrix2d::Identity();
  const Eigen::Vector2d w = lhs.ldlt().solve(residual);
  Eigen::Vector3d shift = jac.transpose() * w;
  const double sn = shift.norm();
  if (sn > 0.06) {
    shift *= 0.06 / std::max(sn, 1e-9);
  }
  return shift;
}

struct legs_result_t {
  std::vector<Eigen::Vector3d> root;
  std::vector<std::array<bool, 2>> lock;
  std::vector<std::array<bool, 2>> pivot;
  double scale = 1.0;
};

legs_result_t solve_legs(const vrm_rig& rig, const std::vector<std::array<Eigen::Vector3d, 12>>& b,
                         const std::vector<compact_extra_t>& e,
                         std::map<int, std::vector<Eigen::Matrix3d>>& world,
                         const std::vector<std::array<bool, 12>>& weak,
                         const std::vector<std::array<bool, 53>>& extra_valid,
                         continuity_state_t& stream, bool full_turns) {
  const size_t T = b.size();
  const auto& idx = rig.idx();
  const auto& bind = rig.bind();
  const double l1 = bind[static_cast<size_t>(idx.lower_leg[0])].norm();
  const double l2 = bind[static_cast<size_t>(idx.foot[0])].norm();

  std::vector<std::array<Eigen::Vector3d, 2>> upper(T), lower(T);
  std::vector<double> leg_lens;
  leg_lens.reserve(T * 2);
  for (size_t t = 0; t < T; ++t) {
    for (int s = 0; s < 2; ++s) {
      const int jh = (s == 0) ? 3 : 9;
      const int jk = (s == 0) ? 4 : 10;
      const int ja = (s == 0) ? 5 : 11;
      const Eigen::Vector3d u = b[t][jk] - b[t][jh];
      const Eigen::Vector3d l = b[t][ja] - b[t][jk];
      upper[t][s] = unit_vec(u);
      lower[t][s] = unit_vec(l);
      leg_lens.push_back(u.norm() + l.norm());
    }
  }
  const double cand_scale = (l1 + l2) / std::max(1e-6, median_of(std::move(leg_lens)));
  const Eigen::Vector3d cand_origin = 0.5 * (b[0][3] + b[0][9]);

  Eigen::Vector3d origin;
  double scale = 1.0;
  stream.origin_scale(cand_origin, cand_scale, origin, scale);

  std::vector<Eigen::Vector3d> root(T);
  std::vector<std::array<Eigen::Vector3d, 2>> offsets(T), free_p(T), ankles(T), raw_ankles(T);
  auto& hip = world[idx.hips];

  for (size_t t = 0; t < T; ++t) {
    const Eigen::Vector3d center = 0.5 * (b[t][3] + b[t][9]);
    root[t] = (center - origin) * scale;
    root[t].y() = 0.0;
    for (int s = 0; s < 2; ++s) {
      offsets[t][s] = hip[t] * bind[static_cast<size_t>(idx.upper_leg[s])];
      free_p[t][s] = offsets[t][s] + l1 * upper[t][s] + l2 * lower[t][s];
      ankles[t][s] = free_p[t][s] + root[t];
      raw_ankles[t][s] = ankles[t][s];
    }
  }

  std::vector<double> foot_ys;
  foot_ys.reserve(T * 6);
  for (size_t t = 0; t < T; ++t) {
    for (int k = 5; k < 11; ++k) foot_ys.push_back(e[t][k].y());
  }
  const double floor_y = std::min(percentile_linear(std::move(foot_ys), 4.0), 0.02);

  std::vector<std::array<bool, 2>> locks(T), pivots(T);
  std::vector<Eigen::Vector2d> low(T), clearance(T);

  for (int side = 0; side < 2; ++side) {
    const int foot_id = idx.foot[side];
    world[foot_id].resize(T);
    const int j = 5 + side * 6;
    std::vector<Eigen::Vector3d> ankle_b(T), knee_b(T);
    std::vector<bool> weak_j(T), valid_toes(T);
    for (size_t t = 0; t < T; ++t) {
      ankle_b[t] = b[t][j];
      knee_b[t] = b[t][j - 1];
      weak_j[t] = weak[t][j];
      const int to0 = 5 + side * 3;
      valid_toes[t] = extra_valid[t][to0] || extra_valid[t][to0 + 1];
    }

    auto sup = compute_support(e, side, floor_y, ankle_b, knee_b, weak_j, valid_toes);
    auto runs = stream.contact_runs(side, ankle_b, sup.lock, sup.pivot);

    bool any_piv = false;
    for (bool p : sup.pivot) {
      if (p) any_piv = true;
    }
    // Pin yaw (and pitch if no pivot) over each contact run.
    for (const auto& [r0, r1] : runs) {
      std::vector<double> ys, ps;
      for (int t = r0; t < r1; ++t) {
        ys.push_back(sup.yaw[static_cast<size_t>(t)]);
        ps.push_back(sup.pitch[static_cast<size_t>(t)]);
      }
      const double ym = median_of(ys);
      const double pm = median_of(ps);
      for (int t = r0; t < r1; ++t) {
        sup.yaw[static_cast<size_t>(t)] = ym;
        if (!any_piv) sup.pitch[static_cast<size_t>(t)] = pm;
      }
    }

    if (full_turns) {
      std::vector<Eigen::Vector3d> heels(T), toes(T);
      for (size_t t = 0; t < T; ++t) {
        const int off = 5 + 3 * side;
        toes[t] = 0.55 * e[t][off] + 0.45 * e[t][off + 1];
        heels[t] = e[t][off + 2];
      }
      sup.yaw = foot_heading_full(heels, toes, hip);
      stream.follow_turn(side, sup.yaw, sup.lock, sup.pivot);
    } else {
      stream.hold_yaw(side, runs, sup.yaw);
    }

    const auto& shoe = rig.shoe_vertices()[side];
    Eigen::Vector3d best_toe = Eigen::Vector3d::Zero();
    double best_sc = 1e30;
    for (const auto& p : shoe) {
      if (p.y() + p.z() < best_sc) {
        best_sc = p.y() + p.z();
        best_toe = p;
      }
    }

    std::vector<Eigen::Vector3d> ankle_s(T), lever(T);
    for (size_t t = 0; t < T; ++t) {
      if (sup.lock[t]) sup.pitch[t] = 0.0;
      const Eigen::Matrix3d wf =
          axis_angle_rot(k_axis_y, sup.yaw[t]) * axis_angle_rot(k_axis_x, sup.pitch[t]);
      world[foot_id][t] = wf;

      double min_y = 1e30;
      const Eigen::RowVector3d ry = wf.row(1);
      for (const auto& p : shoe) min_y = std::min(min_y, ry.dot(p));
      low[t](side) = 0.0016 - min_y;

      lever[t] = wf * best_toe;
      ankle_s[t] = ankles[t][side];
    }

    // Pin ankle positions over contact runs (pivot keeps toe fixed, flat keeps ankle fixed).
    for (const auto& [r0, r1] : runs) {
      bool run_piv = false;
      for (int t = r0; t < r1; ++t) {
        if (sup.pivot[static_cast<size_t>(t)]) run_piv = true;
      }
      if (run_piv) {
        std::vector<Eigen::Vector3d> tips;
        for (int t = r0; t < r1; ++t) {
          tips.push_back(ankle_s[static_cast<size_t>(t)] + lever[static_cast<size_t>(t)]);
        }
        const Eigen::Vector3d anchor = median_vec3(tips);
        for (int t = r0; t < r1; ++t) {
          ankle_s[static_cast<size_t>(t)] = anchor - lever[static_cast<size_t>(t)];
        }
      } else {
        std::vector<Eigen::Vector3d> pts;
        for (int t = r0; t < r1; ++t) pts.push_back(ankle_s[static_cast<size_t>(t)]);
        const Eigen::Vector3d anchor = median_vec3(pts);
        for (int t = r0; t < r1; ++t) ankle_s[static_cast<size_t>(t)] = anchor;
      }
    }
    stream.hold_tip(side, runs, ankle_s, lever);

    for (size_t t = 0; t < T; ++t) {
      ankles[t][side] = ankle_s[t];
      locks[t][side] = sup.lock[t];
      pivots[t][side] = sup.pivot[t];
      clearance[t](side) = std::max(sup.height[t] - 0.02, 0.0) * scale;
    }
  }

  // Pelvis height, roll, and two-bone analytical leg IK.
  const double hip_span =
      (bind[static_cast<size_t>(idx.upper_leg[0])] - bind[static_cast<size_t>(idx.upper_leg[1])])
          .norm();

  for (int s = 0; s < 2; ++s) {
    world[idx.upper_leg[s]].resize(T);
    world[idx.lower_leg[s]].resize(T);
  }

  for (size_t t = 0; t < T; ++t) {
    const std::array<bool, 2> grounded = {locks[t][0] || pivots[t][0], locks[t][1] || pivots[t][1]};
    Eigen::Vector3d delta =
        0.5 * ((ankles[t][0] - raw_ankles[t][0]) + (ankles[t][1] - raw_ankles[t][1]));
    delta.y() = 0.0;
    const double dn = delta.norm();
    if (dn > 0.10) delta *= 0.10 / std::max(dn, 1e-9);
    const Eigen::Vector3d shift = (locks[t][0] && locks[t][1]) ? delta : Eigen::Vector3d::Zero();
    root[t] += shift;
    for (int s = 0; s < 2; ++s) {
      if (!grounded[s]) ankles[t][s] += shift;
    }

    const double lift =
        (grounded[0] || grounded[1]) ? 0.0 : std::min(clearance[t](0), clearance[t](1));
    const double sup_y0 = low[t](0) - free_p[t][0].y();
    const double sup_y1 = low[t](1) - free_p[t][1].y();
    double target_y = std::max(sup_y0, sup_y1) + lift;
    for (int s = 0; s < 2; ++s) {
      ankles[t][s].y() = grounded[s] ? low[t](s) : std::max(free_p[t][s].y() + target_y, low[t](s));
    }

    Eigen::Vector2d desired, reach2, shift_y;
    for (int s = 0; s < 2; ++s) {
      const Eigen::Vector3d horiz = ankles[t][s] - (root[t] + offsets[t][s]);
      const double h2 = horiz.x() * horiz.x() + horiz.z() * horiz.z();
      reach2(s) = (free_p[t][s] - offsets[t][s]).squaredNorm();
      desired(s) = ankles[t][s].y() + std::sqrt(std::max(0.001, reach2(s) - h2));
      shift_y(s) = desired(s) - offsets[t][s].y();
    }

    const double roll = (shift_y(1) - shift_y(0)) / std::max(hip_span, 1e-6);
    double balance = (grounded[0] && grounded[1]) ? 1.0 : 0.0;
    const double max_clr = std::max(std::max(0.0, ankles[t][0].y() - low[t](0)),
                                    std::max(0.0, ankles[t][1].y() - low[t](1)));
    balance = std::max(balance, std::clamp(1.0 - max_clr / 0.045, 0.0, 1.0));
    const double corr = std::clamp(roll, -0.20, 0.20) * balance;
    hip[t] = hip[t] * axis_angle_rot(k_axis_z, corr);

    const std::array<Eigen::Vector3d, 2> new_off = {
        hip[t] * bind[static_cast<size_t>(idx.upper_leg[0])],
        hip[t] * bind[static_cast<size_t>(idx.upper_leg[1])],
    };
    root[t] += 0.5 * ((offsets[t][0] - new_off[0]) + (offsets[t][1] - new_off[1]));
    offsets[t] = new_off;

    const double mean_des =
        0.5 * ((desired(0) - offsets[t][0].y()) + (desired(1) - offsets[t][1].y()));
    target_y += (mean_des - target_y) * balance;

    const Eigen::Vector2d reach(std::sqrt(reach2(0)), std::sqrt(reach2(1)));
    const bool active = ((pivots[t][0] || pivots[t][1]) && grounded[0] && grounded[1]) ||
                        (locks[t][0] && locks[t][1] && reach.maxCoeff() < 0.88 * (l1 + l2));
    if (active) {
      root[t].y() = target_y;
      root[t] += fit_pelvis_single(root[t], offsets[t], ankles[t], reach);
      target_y = root[t].y();
    }

    double ceiling = 1e30;
    for (int s = 0; s < 2; ++s) {
      const Eigen::Vector3d horiz = ankles[t][s] - (root[t] + offsets[t][s]);
      const double h2 = horiz.x() * horiz.x() + horiz.z() * horiz.z();
      const double lim = std::sqrt(std::max((l1 + l2 - 0.0002) * (l1 + l2 - 0.0002) - h2, 0.001));
      ceiling = std::min(ceiling, ankles[t][s].y() + lim - offsets[t][s].y());
    }
    root[t].y() = std::min(target_y, ceiling) - 0.00024;

    for (int s = 0; s < 2; ++s) {
      const Eigen::Vector3d joint_pos = root[t] + offsets[t][s];
      Eigen::Vector3d rvec = ankles[t][s] - joint_pos;
      const double dist = std::clamp(rvec.norm(), std::abs(l1 - l2) + 0.0002, l1 + l2 - 0.0002);
      const Eigen::Vector3d direct = unit_vec(rvec);
      rvec = direct * dist;
      const double along = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist);
      const double away = std::sqrt(std::max(l1 * l1 - along * along, 0.0));
      const Eigen::Vector3d prior = unit_vec(perp_vec(hip[t] * (-k_axis_z), direct));
      const Eigen::Vector3d pole_raw = perp_vec(upper[t][s], direct);
      const double pw = std::clamp((pole_raw.norm() - 0.045) / 0.19, 0.0, 1.0);
      const Eigen::Vector3d pole =
          unit_vec(perp_vec(unit_vec(pole_raw) * pw + prior * (1.0 - pw), direct));
      const Eigen::Vector3d thigh = along * direct + away * pole;
      const Eigen::Vector3d shin = rvec - thigh;

      Eigen::Matrix3d twist_delta = Eigen::Matrix3d::Identity();
      if (full_turns) {
        const double tw = std::atan2(direct.dot(prior.cross(pole)), prior.dot(pole));
        twist_delta = axis_angle_rot(direct, std::clamp(tw, -1.2, 1.2) - tw);
      }

      const std::array<std::pair<int, Eigen::Vector3d>, 2> segs = {
          {{idx.upper_leg[s], thigh}, {idx.lower_leg[s], shin}}};
      const std::array<int, 2> child_ids = {idx.lower_leg[s], idx.foot[s]};
      for (int k = 0; k < 2; ++k) {
        const int jid = segs[k].first;
        const Eigen::Vector3d& v = segs[k].second;
        Eigen::Matrix3d r_j =
            make_basis(v, pole) *
            make_basis(bind[static_cast<size_t>(child_ids[k])], -k_axis_z).transpose();
        if (full_turns) {
          const Eigen::Matrix3d restore = arc_rot(twist_delta * v, v);
          r_j = restore * twist_delta * r_j;
        }
        world[jid][t] = r_j;
      }
    }
  }

  return {std::move(root), std::move(locks), std::move(pivots), scale};
}

std::array<std::vector<Eigen::Vector3d>, 2> apply_hand_targets(
    const vrm_rig& rig, const std::vector<std::array<Eigen::Vector3d, 12>>& b,
    const std::vector<compact_extra_t>& e, std::map<int, std::vector<Eigen::Matrix3d>>& world,
    bool refined) {
  const size_t T = b.size();
  const auto& idx = rig.idx();
  const auto& bind = rig.bind();
  const int head_id = idx.neck_head_chain.back();
  const int neck0_id = idx.neck_head_chain.front();

  std::vector<Eigen::Vector3d> ears(T);
  for (size_t t = 0; t < T; ++t) {
    ears[t] = 0.5 * (e[t][3] + e[t][4]);
    Eigen::Vector3d nudge = Eigen::Vector3d::Zero();
    for (int j : {2, 8}) {
      const Eigen::Vector3d h = b[t][j] - ears[t];
      const double near = std::clamp((0.25 - h.norm()) / 0.1, 0.0, 1.0);
      nudge += unit_vec(h) * near;
    }
    const Eigen::Vector3d up = world[neck0_id][t] * k_axis_y;
    nudge /= std::max(1.0, nudge.norm());
    const Eigen::Matrix3d lean = exp_so3(nudge.cross(up) * 0.30);
    for (size_t ni = 0; ni + 1 < idx.neck_head_chain.size(); ++ni) {
      const int nid = idx.neck_head_chain[ni];
      world[nid][t] = lean * world[nid][t];
    }
  }

  std::vector<Eigen::Vector3d> centers(T);
  std::vector<double> spans;
  spans.reserve(T * 2);
  for (size_t t = 0; t < T; ++t) {
    centers[t] = node_position_rel_hips(rig, world, head_id, t) +
                 world[head_id][t] * Eigen::Vector3d(0.0, 0.054, 0.009);
    for (int j : {0, 6}) {
      spans.push_back((b[t][j + 1] - b[t][j]).norm() + (b[t][j + 2] - b[t][j + 1]).norm());
    }
  }
  const double rig_arm_len = bind[static_cast<size_t>(idx.lower_arm[0])].norm() +
                             bind[static_cast<size_t>(idx.hand[0])].norm();
  const double scale = rig_arm_len / std::max(1e-6, median_of(std::move(spans)));

  std::vector<Eigen::Vector3d> adjust(T);
  for (size_t t = 0; t < T; ++t) {
    const Eigen::Vector3d span = b[t][8] - b[t][2];
    const Eigen::Vector3d sep = node_position_rel_hips(rig, world, idx.hand[1], t) -
                                node_position_rel_hips(rig, world, idx.hand[0], t);
    if (refined) {
      const double dist = span.norm();
      const double close = std::clamp((0.26 - dist) / 0.12, 0.0, 1.0);
      const double sz = std::clamp(dist * scale * 0.86, 0.066, 0.13);
      const Eigen::Vector3d goal = unit_vec(span) * sz;
      const double coll = std::clamp((0.085 - sep.norm()) / 0.055, 0.0, 1.0);
      const double blend = std::max(close, coll);
      adjust[t] = 0.5 * blend * (goal - sep);
    } else {
      const Eigen::Vector3d delta = scale * span;
      const double agree = std::clamp(unit_vec(delta).dot(unit_vec(sep)), 0.0, 1.0);
      const Eigen::Vector3d dir = unit_vec(unit_vec(delta) + agree * unit_vec(sep));
      const Eigen::Vector3d combined = dir * std::min(0.12, delta.norm());
      const double blend = std::clamp((0.32 - sep.norm()) / 0.20, 0.0, 1.0);
      adjust[t] = (combined - sep) * blend * 0.5;
    }
  }

  for (int side = 0; side < 2; ++side) {
    const int sh_id = idx.shoulder[side];
    const int ua_id = idx.upper_arm[side];
    const int la_id = idx.lower_arm[side];
    const int ha_id = idx.hand[side];
    const int idx_prox = idx.fingers[side][1][0];
    if (sh_id < 0 || ua_id < 0 || la_id < 0 || ha_id < 0) continue;

    const int jw = (side == 0) ? 2 : 8;
    const double sign = (side == 0) ? -1.0 : 1.0;

    // head_contact across the window.
    std::vector<Eigen::Vector3d> measured(T), guide(T), wrist0(T);
    std::vector<double> close(T);
    std::vector<bool> close_mask(T, false);

    for (size_t t = 0; t < T; ++t) {
      wrist0[t] = node_position_rel_hips(rig, world, ha_id, t);
      const Eigen::Vector3d rel = b[t][jw] - ears[t];
      const Eigen::Matrix3d& head = world[head_id][t];
      measured[t] = head.transpose() * rel;
      const Eigen::Vector3d radial = head * unit_vec(measured[t]);
      close[t] = std::clamp((0.26 - measured[t].norm()) / 0.10, 0.0, 1.0);
      close_mask[t] = close[t] > 0.01;

      const Eigen::Vector3d up = unit_vec(world[ua_id][t] * bind[static_cast<size_t>(la_id)]);
      const Eigen::Vector3d lo = unit_vec(world[la_id][t] * bind[static_cast<size_t>(ha_id)]);
      const Eigen::Vector3d push = 2.0 * radial - up * up.dot(radial) - lo * lo.dot(radial);
      guide[t] = unit_vec(push);
    }

    for (const auto& [e0, e1] : label_runs_1d(close_mask)) {
      std::vector<Eigen::Vector3d> ep(measured.begin() + e0, measured.begin() + e1);
      const Eigen::Vector3d dir = median_vec3(ep);
      const double prod = dir.x() * dir.z();
      const double s_side = (prod > 0.0) ? 1.0 : ((prod < 0.0) ? -1.0 : 0.0);
      for (int t = e0; t < e1; ++t) {
        const size_t ti = static_cast<size_t>(t);
        const Eigen::Vector3d tang = unit_vec(measured[ti].cross(k_axis_y)) * s_side;
        const Eigen::Vector3d appr = unit_vec(measured[ti]) + 0.75 * tang;
        guide[ti] = unit_vec(world[head_id][ti] * appr);
      }
    }

    for (size_t t = 0; t < T; ++t) {
      const Eigen::Vector3d collar = world[sh_id][t] * bind[static_cast<size_t>(ua_id)];
      const Eigen::Vector3d turn = log_so3(arc_rot(collar, collar + 0.06 * guide[t]));
      world[sh_id][t] = exp_so3(turn * close[t]) * world[sh_id][t];

      const Eigen::Vector3d shoulder = node_position_rel_hips(rig, world, ua_id, t);
      const Eigen::Vector3d link = node_position_rel_hips(rig, world, ha_id, t) - shoulder;
      const Eigen::Vector3d h = centers[t] - shoulder;
      const Eigen::Vector3d u = unit_vec(h);
      const double len = std::max(h.norm(), 1e-6);
      const double rad = link.norm();
      const double axial =
          std::clamp((rad * rad + len * len - 0.137 * 0.137) / (2.0 * len), -rad, rad);
      const double side_r = std::sqrt(std::max(0.0, rad * rad - axial * axial));
      const Eigen::Vector3d reach = wrist0[t] - centers[t];
      Eigen::Vector3d tang = guide[t] * close[t] + (1.0 - close[t]) * unit_vec(reach);
      tang = unit_vec(tang - tang.dot(u) * u);
      const Eigen::Vector3d target = shoulder + u * axial + tang * side_r;
      const Eigen::Vector3d radial = unit_vec(target - centers[t]);

      Eigen::Vector3d goal = wrist0[t] + sign * adjust[t];
      if (refined) {
        const double contact =
            close[t] * std::clamp((0.225 - (goal - centers[t]).norm()) / 0.105, 0.15, 0.75);
        goal += (target - goal) * contact;
      } else {
        goal += (target - goal) * close[t];
      }

      // Skirt repulsion near waist and below.
      const Eigen::Matrix3d& hip_r = world[idx.hips][t];
      const Eigen::Vector3d hips_p = hip_r.transpose() * goal;
      const Eigen::Vector3d horiz(hips_p.x(), 0.0, hips_p.z());
      const double push = std::clamp(0.145 - 0.42 * hips_p.y() - horiz.norm(), 0.0, 0.062) *
                          std::clamp((0.105 - hips_p.y()) / 0.10, 0.0, 1.0);
      goal += hip_r * (unit_vec(horiz) * push);

      // 4 iterations of damped least squares on upper/lower arm.
      const double coupling_w = 12.0 / 25.0;
      const double lim = refined ? 0.075 : 0.19;
      const double freedom = (refined ? 0.35 : 0.76) * close[t];
      for (int it = 0; it < 4; ++it) {
        const Eigen::Vector3d upper = world[ua_id][t] * bind[static_cast<size_t>(la_id)];
        const Eigen::Vector3d lower = world[la_id][t] * bind[static_cast<size_t>(ha_id)];
        const Eigen::Vector3d wrist = node_position_rel_hips(rig, world, ha_id, t);
        const Eigen::Vector3d d = goal - wrist;

        const Eigen::Matrix3d j1 = skew_from_vec(upper);
        const Eigen::Matrix3d j2 = skew_from_vec(lower);
        const Eigen::Vector3d axis = unit_vec(upper.cross(lower));
        const Eigen::Vector3d bend_resp = (j2 - j1) * axis;
        const Eigen::Matrix3d normal = j1 * j1.transpose() + j2 * j2.transpose() -
                                       coupling_w * (bend_resp * bend_resp.transpose());
        Eigen::Vector3d rhs = (normal + 0.012 * Eigen::Matrix3d::Identity()).ldlt().solve(d);

        const Eigen::Vector3d outward = unit_vec(wrist - centers[t] + 0.105 * radial);
        const double depth = std::max(0.0, 0.136 - (wrist - centers[t]).norm());
        const Eigen::Vector3d pressure =
            outward * (depth / (0.012 + outward.dot(normal * outward)));
        rhs = (1.0 - freedom) * rhs + freedom * pressure;
        const Eigen::Vector3d coupling = axis * (coupling_w * bend_resp.dot(rhs));

        const Eigen::Vector3d t1 = j1.transpose() * rhs + coupling;
        const Eigen::Vector3d t2 = j2.transpose() * rhs - coupling;
        const Eigen::Matrix3d r1 = exp_so3(t1 * std::min(1.0, lim / std::max(t1.norm(), 1e-6)));
        const Eigen::Matrix3d r2 = exp_so3(t2 * std::min(1.0, lim / std::max(t2.norm(), 1e-6)));
        world[ua_id][t] = r1 * world[ua_id][t];
        world[la_id][t] = r2 * world[la_id][t];
        world[ha_id][t] = r2 * world[ha_id][t];
      }

      // 4 iterations of face/forearm clearance.
      for (int it = 0; it < 4; ++it) {
        const Eigen::Vector3d wrist = node_position_rel_hips(rig, world, ha_id, t);
        const Eigen::Vector3d u = world[ua_id][t] * bind[static_cast<size_t>(la_id)];
        Eigen::Vector3d v = world[la_id][t] * bind[static_cast<size_t>(ha_id)];
        Eigen::Vector3d closest = wrist;
        if (refined) {
          const double f = std::clamp(
              (centers[t] - wrist + v).dot(v) / std::max(1e-12, v.squaredNorm()), 0.0, 1.0);
          closest = wrist - (1.0 - f) * v;
          v *= f;
        }
        const double depth =
            std::max(0.0, (refined ? 0.139 : 0.131) - (closest - centers[t]).norm());
        if (depth <= 0.0) break;
        const Eigen::Vector3d outward = unit_vec(closest - centers[t]);
        const Eigen::Vector3d g1 = u.cross(outward);
        const Eigen::Vector3d g2 = v.cross(outward);
        const double alpha = depth / (0.002 + g1.squaredNorm() + g2.squaredNorm());
        world[ua_id][t] = exp_so3(g1 * alpha) * world[ua_id][t];
        const Eigen::Matrix3d rot = exp_so3(g2 * alpha);
        world[la_id][t] = rot * world[la_id][t];
        world[ha_id][t] = rot * world[ha_id][t];
      }

      // Keep palm tangent to head.
      if (idx_prox >= 0) {
        const Eigen::Vector3d wrist = node_position_rel_hips(rig, world, ha_id, t);
        const Eigen::Vector3d outward = unit_vec(wrist - centers[t]);
        const Eigen::Vector3d palm =
            unit_vec(world[ha_id][t] * bind[static_cast<size_t>(idx_prox)]);
        const double inward = std::min(palm.dot(outward), 0.0);
        const Eigen::Vector3d turn = log_so3(arc_rot(palm, unit_vec(palm - inward * outward)));
        world[ha_id][t] = exp_so3(turn * close[t]) * world[ha_id][t];
      }
    }
  }

  std::array<std::vector<Eigen::Vector3d>, 2> wrists_hips;
  wrists_hips[0].resize(T);
  wrists_hips[1].resize(T);
  for (size_t t = 0; t < T; ++t) {
    const Eigen::Matrix3d ht = world[idx.hips][t].transpose();
    wrists_hips[0][t] = ht * node_position_rel_hips(rig, world, idx.hand[0], t);
    wrists_hips[1][t] = ht * node_position_rel_hips(rig, world, idx.hand[1], t);
  }
  return wrists_hips;
}

void clear_fingers(const vrm_rig& rig, std::map<int, std::vector<Eigen::Matrix3d>>& world,
                   const std::vector<std::vector<Eigen::Matrix3d>>& local, bool refined) {
  const auto& idx = rig.idx();
  const auto& bind = rig.bind();
  const auto& parents = rig.parents();
  const int head_id = idx.neck_head_chain.back();
  const std::array<int, 2> hand_ids = {idx.hand[0], idx.hand[1]};
  if (hand_ids[0] < 0 || hand_ids[1] < 0) return;

  const size_t T = world[head_id].size();

  // Build sorted descendant chain for each hand (includes hand itself at index 0).
  std::array<std::vector<int>, 2> subtrees;
  for (int s = 0; s < 2; ++s) {
    std::set<int> in_tree = {hand_ids[s]};
    subtrees[s].push_back(hand_ids[s]);
    for (size_t k = 0; k < rig.num_nodes(); ++k) {
      int cur = static_cast<int>(k);
      if (cur == hand_ids[s]) continue;
      bool under = false;
      while (cur >= 0) {
        if (cur == hand_ids[s]) {
          under = true;
          break;
        }
        cur = parents[static_cast<size_t>(cur)];
      }
      if (under) {
        subtrees[s].push_back(static_cast<int>(k));
      }
    }
  }

  auto correction_vec = [](const Eigen::Vector3d& arm, const Eigen::Vector3d& delta,
                           double radius) -> Eigen::Vector3d {
    const double gap = delta.norm();
    const double shift = std::max(0.0, radius - gap);
    if (shift <= 0.0) return Eigen::Vector3d::Zero();
    const Eigen::Vector3d jac = arm.cross(unit_vec(delta));
    return jac * (shift / (jac.squaredNorm() + 0.0003));
  };

  for (size_t t = 0; t < T; ++t) {
    const Eigen::Vector3d center = node_position_rel_hips(rig, world, head_id, t) +
                                   world[head_id][t] * Eigen::Vector3d(0.0, 0.054, 0.009);
    std::array<Eigen::Vector3d, 2> wrists = {
        node_position_rel_hips(rig, world, hand_ids[0], t),
        node_position_rel_hips(rig, world, hand_ids[1], t),
    };

    // Precompute hand-relative offsets of each finger subtree.
    std::array<std::vector<Eigen::Vector3d>, 2> lever;
    for (int s = 0; s < 2; ++s) {
      std::map<int, Eigen::Vector3d> chain_pos;
      std::map<int, Eigen::Matrix3d> chain_rot;
      chain_pos[hand_ids[s]] = Eigen::Vector3d::Zero();
      chain_rot[hand_ids[s]] = world[hand_ids[s]][t];
      lever[s].reserve(subtrees[s].size());
      lever[s].push_back(Eigen::Vector3d::Zero());
      for (size_t m = 1; m < subtrees[s].size(); ++m) {
        const int j = subtrees[s][m];
        const int p = parents[static_cast<size_t>(j)];
        chain_pos[j] = chain_pos[p] + chain_rot[p] * bind[static_cast<size_t>(j)];
        chain_rot[j] = chain_rot[p] * local[t][static_cast<size_t>(j)];
        lever[s].push_back(chain_pos[j]);
      }
    }

    const size_t n0 = lever[0].size();
    const size_t n1 = lever[1].size();
    if (n0 == 0 || n1 == 0) continue;

    for (int iter = 0; iter < 8; ++iter) {
      bool moved = false;
      std::array<std::vector<Eigen::Vector3d>, 2> pts;
      for (int s = 0; s < 2; ++s) {
        pts[s].resize(lever[s].size());
        for (size_t m = 0; m < lever[s].size(); ++m) {
          pts[s][m] = wrists[s] + lever[s][m];
        }
      }

      // Closest inter-hand pair.
      size_t best_l = 0, best_r = 0;
      double best_d2 = 1e30;
      for (size_t i = 0; i < n0; ++i) {
        for (size_t j = 0; j < n1; ++j) {
          const double d2 = (pts[0][i] - pts[1][j]).squaredNorm();
          if (d2 < best_d2) {
            best_d2 = d2;
            best_l = i;
            best_r = j;
          }
        }
      }

      for (int s = 0; s < 2; ++s) {
        const int o = 1 - s;
        const size_t i_pair = (s == 0) ? best_l : best_r;
        const size_t j_pair = (s == 0) ? best_r : best_l;

        // Closest point on hand s to head center.
        size_t best_h = 0;
        double min_h = 1e30;
        for (size_t m = 0; m < pts[s].size(); ++m) {
          const double d = (pts[s][m] - center).norm();
          if (d < min_h) {
            min_h = d;
            best_h = m;
          }
        }
        const Eigen::Vector3d h_vec = pts[s][best_h] - center;
        const double limit = (min_h < 0.16) ? 0.12 : (refined ? 0.08 : 0.04);
        Eigen::Vector3d turn = correction_vec(lever[s][best_h], h_vec, refined ? 0.126 : 0.122);

        const Eigen::Vector3d sep = pts[s][i_pair] - pts[o][j_pair];
        if (refined) {
          const double gap = sep.norm();
          auto mean_knuckles = [&](int side_k) -> Eigen::Vector3d {
            constexpr std::array<size_t, 5> kn = {1, 5, 9, 13, 17};
            Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            int cnt = 0;
            for (size_t ki : kn) {
              if (ki < pts[side_k].size()) {
                sum += pts[side_k][ki];
                ++cnt;
              }
            }
            return (cnt > 0) ? (sum / static_cast<double>(cnt)) : wrists[side_k];
          };
          const Eigen::Vector3d away = unit_vec(mean_knuckles(s) - mean_knuckles(o));
          const Eigen::Vector3d normal = unit_vec(unit_vec(sep) + 0.9 * away);
          turn += 0.72 * correction_vec(lever[s][i_pair], normal * gap, 0.022);
        } else {
          turn += 0.5 * correction_vec(lever[s][i_pair], sep, 0.017);
        }

        const double tn = turn.norm();
        if (tn > 1e-12) {
          moved = true;
          const Eigen::Vector3d step = turn * std::min(1.0, limit / std::max(1e-6, tn));
          const Eigen::Matrix3d delta = exp_so3(step);
          world[hand_ids[s]][t] = delta * world[hand_ids[s]][t];
          for (auto& lv : lever[s]) {
            lv = delta * lv;
          }
        }
      }
      if (!moved) break;
    }
  }
}

void apply_secondary(const vrm_rig& rig, const std::map<int, std::vector<Eigen::Matrix3d>>& world,
                     std::vector<std::vector<Eigen::Matrix3d>>& local,
                     const std::vector<Eigen::Vector3d>& root,
                     const std::array<std::vector<Eigen::Vector3d>, 2>& wrists_hips, bool refined) {
  const auto& idx = rig.idx();
  const auto& bind = rig.bind();
  const size_t T = root.size();

  // Optional skirt hem response to thigh angles and nearby hands.
  if (!idx.skirt_hem.empty()) {
    const auto& hem = idx.skirt_hem;
    const size_t nh = hem.size();
    std::vector<Eigen::Vector3d> radial(nh);
    for (size_t k = 0; k < nh; ++k) {
      const Eigen::Vector3d b = bind[static_cast<size_t>(hem[k])];
      radial[k] = unit_vec(Eigen::Vector3d(b.x(), 0.0, b.z()));
    }

    const auto& hip_w = world.at(idx.hips);
    const std::array<int, 2> ul = {idx.upper_leg[0], idx.upper_leg[1]};
    const std::array<int, 2> ll = {idx.lower_leg[0], idx.lower_leg[1]};
    const auto& w_ul0 = world.at(ul[0]);
    const auto& w_ul1 = world.at(ul[1]);
    const std::array<Eigen::Vector3d, 2> bind_ul = {
        unit_vec(bind[static_cast<size_t>(ll[0])]),
        unit_vec(bind[static_cast<size_t>(ll[1])]),
    };

    for (size_t t = 0; t < T; ++t) {
      const Eigen::Matrix3d ht = hip_w[t].transpose();
      const std::array<Eigen::Vector3d, 2> leg = {
          ht * w_ul0[t] * bind_ul[0],
          ht * w_ul1[t] * bind_ul[1],
      };

      for (size_t k = 0; k < nh; ++k) {
        const Eigen::Vector3d& r = radial[k];
        std::array<double, 2> bend_s;
        for (int s = 0; s < 2; ++s) {
          const double reach = std::atan2(leg[s].dot(r), -leg[s].y());
          const double bias = std::clamp(1.0 + (2 * s - 1) * r.x() * 1.38, 0.0, 1.0);
          bend_s[s] = std::clamp(reach - 0.24, 0.0, 1.2) * bias;
        }
        double pressure = 0.0;
        for (int s = 0; s < 2; ++s) {
          const Eigen::Vector3d& hw = wrists_hips[s][t];
          const double ov = std::clamp((0.31 - hw.dot(r)) / 0.12, 0.0, 1.0);
          const Eigen::Vector3d hxz = unit_vec(Eigen::Vector3d(hw.x(), 0.0, hw.z()));
          const double fac = std::clamp((hxz.dot(r) - 0.48) / 0.44, 0.0, 1.0);
          const double low_w = std::clamp((0.035 - hw.y()) / 0.13, 0.0, 1.0);
          pressure = std::max(pressure, ov * fac * low_w);
        }
        const double flare = std::max(bend_s[0], bend_s[1]);
        const double turn =
            0.83 * flare - 0.45 * pressure * std::clamp(1.0 - 2.0 * flare, 0.0, 1.0);
        const Eigen::Vector3d axis = (-k_axis_y).cross(r);
        local[t][static_cast<size_t>(hem[k])] = exp_so3(turn * axis);
      }
    }
  }

  // Optional multi-bone skirt chains from VRM secondaryAnimation.
  const auto& parents = rig.parents();
  auto find_ancestor_world = [&](int node_id) -> const std::vector<Eigen::Matrix3d>* {
    int anc = parents[static_cast<size_t>(node_id)];
    while (anc >= 0) {
      auto it = world.find(anc);
      if (it != world.end()) return &it->second;
      anc = parents[static_cast<size_t>(anc)];
    }
    return nullptr;
  };
  const auto root_acc_all = gradient_1d(gradient_1d(root));

  if (!idx.skirt_chains.empty()) {
    const std::array<int, 2> ul = {idx.upper_leg[0], idx.upper_leg[1]};
    const std::array<int, 2> ll = {idx.lower_leg[0], idx.lower_leg[1]};
    const auto& w_ul0 = world.at(ul[0]);
    const auto& w_ul1 = world.at(ul[1]);
    const std::array<Eigen::Vector3d, 2> bind_ul = {
        unit_vec(bind[static_cast<size_t>(ll[0])]),
        unit_vec(bind[static_cast<size_t>(ll[1])]),
    };

    for (const auto& chain : idx.skirt_chains) {
      if (chain.empty()) continue;
      const auto* p_rot_ptr = find_ancestor_world(chain[0]);
      if (p_rot_ptr == nullptr) continue;
      const auto& p_rot = *p_rot_ptr;

      const Eigen::Vector3d b0 = bind[static_cast<size_t>(chain[0])];
      const Eigen::Vector3d radial = unit_vec(Eigen::Vector3d(b0.x(), 0.0, b0.z()));
      const Eigen::Vector3d rest_dir =
          (chain.size() >= 2 && bind[static_cast<size_t>(chain[1])].norm() > 1e-4)
              ? unit_vec(bind[static_cast<size_t>(chain[1])])
              : unit_vec(Eigen::Vector3d(radial.x() * 0.35, -0.94, radial.z() * 0.35));
      const double grav_w = (radial.z() > 0.15) ? 0.65 : 0.45;
      const Eigen::Vector3d tan_axis = unit_vec((-k_axis_y).cross(radial));

      std::vector<Eigen::Vector3d> rot_total(T, Eigen::Vector3d::Zero());
      for (size_t t = 0; t < T; ++t) {
        const Eigen::Matrix3d pt = p_rot[t].transpose();
        const Eigen::Vector3d down_in_p = pt * (-k_axis_y);
        const Eigen::Vector3d world_acc =
            (root_acc_all[t] * (k_fps * k_fps)).cwiseMax(-12.0).cwiseMin(12.0);
        const Eigen::Vector3d inertia_in_p = pt * (-world_acc);

        const std::array<Eigen::Vector3d, 2> leg = {
            pt * w_ul0[t] * bind_ul[0],
            pt * w_ul1[t] * bind_ul[1],
        };
        double flare = 0.0;
        for (int s = 0; s < 2; ++s) {
          const double side_sign = (s == 0) ? -1.0 : 1.0;
          const double bias = std::clamp(0.8 + side_sign * radial.x() * 1.3, 0.0, 1.0);
          const double align = leg[s].dot(radial);
          if (align > 0.15) {
            const double reach = std::atan2(align, std::max(0.15, -leg[s].y()));
            flare = std::max(flare, std::clamp(reach - 0.38, 0.0, 0.85) * bias);
          }
        }

        const Eigen::Vector3d grav_target = unit_vec(down_in_p + 0.35 * radial);
        Eigen::Vector3d target_dir =
            unit_vec((1.0 - grav_w) * rest_dir + grav_w * grav_target + 0.015 * inertia_in_p);
        if (flare > 1e-4 && tan_axis.norm() > 1e-6) {
          target_dir = unit_vec(axis_angle_rot(tan_axis, flare * 0.75) * target_dir);
        }
        Eigen::Vector3d rv = log_so3(arc_rot(rest_dir, target_dir));
        const double ang = rv.norm();
        if (ang > 0.90) rv *= (0.90 / ang);
        rot_total[t] = rv;
      }

      double wsum = 0.0;
      std::vector<double> weights(chain.size());
      for (size_t ci = 0; ci < chain.size(); ++ci) {
        weights[ci] = 0.60 * std::pow(0.48, static_cast<double>(ci));
        wsum += weights[ci];
      }
      for (size_t ci = 0; ci < chain.size(); ++ci) {
        const int nid = chain[ci];
        const size_t delay = std::min<size_t>(ci, 2);
        const double w = weights[ci] / std::max(wsum, 1e-9);
        for (size_t t = 0; t < T; ++t) {
          const size_t src_t = (t >= delay) ? (t - delay) : 0;
          local[t][static_cast<size_t>(nid)] = exp_so3(rot_total[src_t] * w);
        }
      }
    }
  }

  // Optional scarf and frill chains from VRM secondaryAnimation.
  auto apply_drape_chains = [&](const std::vector<std::vector<int>>& chains, double grav_w) {
    for (const auto& chain : chains) {
      if (chain.empty()) continue;
      const auto* p_rot_ptr = find_ancestor_world(chain[0]);
      if (p_rot_ptr == nullptr) continue;
      const auto& p_rot = *p_rot_ptr;

      std::vector<Eigen::Vector3d> drive(T, Eigen::Vector3d::Zero());
      for (size_t t = 0; t < T; ++t) {
        const Eigen::Matrix3d pt = p_rot[t].transpose();
        const Eigen::Vector3d down_in_p = pt * (-k_axis_y);
        const Eigen::Vector3d world_acc =
            (root_acc_all[t] * (k_fps * k_fps)).cwiseMax(-12.0).cwiseMin(12.0);
        const Eigen::Vector3d inertia_in_p = pt * (-world_acc);
        const Eigen::Vector3d target_dir =
            unit_vec((1.0 - grav_w) * (-k_axis_y) + grav_w * down_in_p + 0.012 * inertia_in_p);
        drive[t] = log_so3(arc_rot(-k_axis_y, target_dir)).cwiseMax(-0.55).cwiseMin(0.55);
      }
      for (size_t ci = 0; ci < chain.size(); ++ci) {
        const int nid = chain[ci];
        const double w = 0.65 / static_cast<double>(ci + 1);
        for (size_t t = 0; t < T; ++t) {
          local[t][static_cast<size_t>(nid)] = exp_so3(drive[t] * w);
        }
      }
    }
  };
  apply_drape_chains(idx.scarf_chains, 0.45);
  apply_drape_chains(idx.frill_chains, 0.30);

  // Optional hair chains under head.
  if (!idx.hair_chains.empty()) {
    const int head_id = idx.neck_head_chain.back();
    const auto& head_w = world.at(head_id);
    const auto& root_acc = root_acc_all;

    std::vector<Eigen::Vector3d> drive(T);
    for (size_t t = 0; t < T; ++t) {
      const Eigen::Vector3d hv =
          (t > 0) ? log_so3(head_w[t - 1].transpose() * head_w[t]) : Eigen::Vector3d::Zero();
      const Eigen::Vector3d acc = (head_w[t].transpose() * root_acc[t]) * (k_fps * k_fps);
      const Eigen::Vector3d rest_v =
          refined ? (0.40 * log_so3(arc_rot(-k_axis_y, head_w[t].transpose() * (-k_axis_y))))
                  : (-0.32 * log_so3(head_w[t]));
      drive[t] = rest_v - hv * 1.65 + k_axis_y.cross(acc) * 0.012;
    }
    if (T >= 2) {
      const Eigen::Vector3d hv0 = log_so3(head_w[0].transpose() * head_w[1]);
      const Eigen::Vector3d acc0 = (head_w[0].transpose() * root_acc[0]) * (k_fps * k_fps);
      const Eigen::Vector3d rest0 =
          refined ? (0.40 * log_so3(arc_rot(-k_axis_y, head_w[0].transpose() * (-k_axis_y))))
                  : (-0.32 * log_so3(head_w[0]));
      drive[0] = rest0 - hv0 * 1.65 + k_axis_y.cross(acc0) * 0.012;
    }

    for (const auto& chain : idx.hair_chains) {
      for (size_t ci = 0; ci < chain.size(); ++ci) {
        const int nid = chain[ci];
        const double w = (ci == 0) ? 0.7 : (0.4 / static_cast<double>(ci + 1));
        for (size_t t = 0; t < T; ++t) {
          const size_t src_t = (t >= ci) ? (t - ci) : 0;
          const Eigen::Vector3d d = drive[src_t].cwiseMax(-0.38).cwiseMin(0.38) * w;
          local[t][static_cast<size_t>(nid)] = exp_so3(d);
        }
      }
    }
  }
}

}  // namespace

continuity_state_t::continuity_state_t(
    const vrm_rig& rig, const std::vector<std::array<Eigen::Vector3d, 12>>& body_solver_mm,
    bool smoothing) {
  if (smoothing) {
    upper = std::make_unique<upper_filter>(rig);
  }
  std::vector<std::array<Eigen::Vector3d, 12>> b_canon(body_solver_mm.size());
  for (size_t t = 0; t < body_solver_mm.size(); ++t) {
    for (int j = 0; j < 12; ++j) {
      b_canon[t][j] = solver_mm_to_canon_m(body_solver_mm[t][j]);
    }
  }
  heading = compute_facing(b_canon);
}

void continuity_state_t::origin_scale(const Eigen::Vector3d& cand_origin, double cand_scale,
                                      Eigen::Vector3d& out_origin, double& out_scale) {
  if (!has_origin) {
    origin = cand_origin;
    scale = cand_scale;
    has_origin = true;
  }
  out_origin = origin;
  out_scale = scale;
}

double continuity_state_t::blink_at(double t_sec) const {
  const double seconds = t_sec + static_cast<double>(offset) / k_fps;
  double rem = std::fmod(seconds, 3.8);
  if (rem < 0.0) rem += 3.8;
  const double u = (rem - 2.4) / 0.051;
  return std::exp(-0.5 * u * u);
}

std::vector<std::pair<int, int>> continuity_state_t::contact_runs(
    int side, const std::vector<Eigen::Vector3d>& ankle, std::vector<bool>& lock,
    const std::vector<bool>& pivot) {
  const size_t T = ankle.size();
  const auto grad = gradient_1d(ankle);

  if (has_foot[side]) {
    const Eigen::Vector3d& anchor = foot[side];
    for (size_t t = start; t < T; ++t) {
      const double dist = std::hypot(ankle[t].x() - anchor.x(), ankle[t].z() - anchor.z());
      const double spd = grad[t].norm() * k_fps;
      if (pivot[t] || ankle[t].y() > 0.14 || dist > 0.11 || (spd > 0.50 && ankle[t].y() > 0.09)) {
        break;
      }
      if (spd > 0.30 && ankle[t].y() > 0.07 &&
          (dist > 0.05 || ankle[t].y() > std::max(0.115, anchor.y() + 0.025))) {
        break;
      }
      lock[t] = true;
    }
  }

  if (!has_foot[side] && !pivot.back()) {
    const double spd_last = grad.back().norm() * k_fps;
    if (ankle.back().y() < 0.105 && spd_last < 0.22) {
      lock.back() = true;
    }
  }

  if (lock.back()) {
    if (!has_foot[side]) {
      foot[side] = ankle.back();
      has_foot[side] = true;
    }
  } else {
    has_foot[side] = false;
  }

  std::vector<bool> mask(T);
  for (size_t t = 0; t < T; ++t) mask[t] = lock[t] || pivot[t];
  return label_runs_1d(mask);
}

void continuity_state_t::clear_floor(const vrm_rig& rig,
                                     std::vector<std::vector<Eigen::Matrix3d>>& local,
                                     std::vector<Eigen::Vector3d>& root) {
  const auto& idx = rig.idx();
  const auto& bind = rig.bind();
  const std::array<int, 7> nodes = {idx.hips,    idx.upper_leg[0], idx.lower_leg[0],
                                    idx.foot[0], idx.upper_leg[1], idx.lower_leg[1],
                                    idx.foot[1]};
  constexpr std::array<double, 3> fracs = {0.25, 0.5, 0.75};

  for (size_t t = start; t < stop; ++t) {
    std::array<Eigen::Matrix3d, 7> q;
    for (int k = 0; k < 7; ++k) {
      q[k] = local[t][static_cast<size_t>(nodes[k])];
    }

    if (has_last_leg) {
      std::array<Eigen::Vector3d, 7> delta;
      for (int k = 0; k < 7; ++k) {
        delta[k] = log_so3(last_leg_rot[k].transpose() * q[k]);
      }

      for (int side = 0; side < 2; ++side) {
        const int base = (side == 0) ? 1 : 4;
        const auto& shoe = rig.shoe_vertices()[side];
        double lift_needed = 0.0;

        for (int fi = 0; fi < 3; ++fi) {
          const double f = fracs[fi];
          double y = last_leg_height + (root[t].y() - last_leg_height) * f;
          Eigen::RowVector3d axis = (last_leg_rot[0] * exp_so3(f * delta[0])).row(1);
          for (int j = base; j < base + 3; ++j) {
            y += axis.dot(bind[static_cast<size_t>(nodes[j])]);
            axis = axis * (last_leg_rot[j] * exp_so3(f * delta[j]));
          }
          double min_shoe = 1e30;
          for (const auto& p : shoe) min_shoe = std::min(min_shoe, axis.dot(p));
          y += min_shoe;
          lift_needed = std::max(lift_needed, (0.00015 - y) / f);
        }
        root[t].y() += lift_needed;
      }
    }

    last_leg_rot = q;
    last_leg_height = root[t].y();
    has_last_leg = true;
  }
}

void continuity_state_t::follow_turn(int side, std::vector<double>& yaw_vec,
                                     const std::vector<bool>& lock,
                                     const std::vector<bool>& pivot) {
  bool has_p = has_turn_yaw[side];
  double prev = turn_yaw[side];
  for (size_t t = start; t < stop; ++t) {
    if (has_p) {
      yaw_vec[t] = prev + wrap_angle(yaw_vec[t] - prev);
    }
    prev = yaw_vec[t];
    has_p = true;
  }
  has_turn_yaw[side] = has_p;
  turn_yaw[side] = prev;
  if (stop > 0 && (lock[stop - 1] || pivot[stop - 1])) {
    has_yaw[side] = true;
    yaw[side] = prev;
  } else {
    has_yaw[side] = false;
  }
}

void continuity_state_t::hold_yaw(int side, const std::vector<std::pair<int, int>>& runs,
                                  std::vector<double>& yaw_vec) {
  if (has_yaw[side]) {
    for (const auto& [r0, r1] : runs) {
      if (static_cast<int>(start) >= r0 && static_cast<int>(start) < r1) {
        for (int t = r0; t < r1; ++t) yaw_vec[static_cast<size_t>(t)] = yaw[side];
      }
    }
  }
  bool in_run = false;
  if (stop > 0) {
    const int last_t = static_cast<int>(stop - 1);
    for (const auto& [r0, r1] : runs) {
      if (last_t >= r0 && last_t < r1) {
        in_run = true;
        break;
      }
    }
  }
  has_yaw[side] = in_run;
  if (in_run) yaw[side] = yaw_vec[stop - 1];
}

void continuity_state_t::hold_tip(int side, const std::vector<std::pair<int, int>>& runs,
                                  std::vector<Eigen::Vector3d>& foot_vec,
                                  const std::vector<Eigen::Vector3d>& lever) {
  if (has_tip[side]) {
    for (const auto& [r0, r1] : runs) {
      if (static_cast<int>(start) >= r0 && static_cast<int>(start) < r1) {
        for (int t = r0; t < r1; ++t) {
          foot_vec[static_cast<size_t>(t)] = tip[side] - lever[static_cast<size_t>(t)];
        }
      }
    }
  }
  if (stop > 0 && has_yaw[side]) {
    has_tip[side] = true;
    tip[side] = foot_vec[stop - 1] + lever[stop - 1];
  } else {
    has_tip[side] = false;
  }
}

primitive_motion_solver::primitive_motion_solver(std::vector<calibrated_camera_t> cameras,
                                                 const vrm_rig& rig, bool refined, bool smoothing)
    : cameras_(std::move(cameras)),
      rig_(rig),
      refined_(refined),
      smoothing_(smoothing),
      stance_(rig, smoothing) {}

bool solved_pose_t::is_finite() const {
  const auto finite = [](const auto& value) { return value.allFinite(); };
  return root_pos.allFinite() && heading.allFinite() && std::isfinite(blink) &&
         std::isfinite(scale) && scale > 0.0 && std::all_of(xyz_mm.begin(), xyz_mm.end(), finite) &&
         std::all_of(body_canon_m.begin(), body_canon_m.end(), finite) &&
         std::all_of(local_rot.begin(), local_rot.end(), finite);
}

void primitive_motion_solver::reset() {
  reference_.reset();
  clear_history();
}

void primitive_motion_solver::clear_history() {
  track_id_.reset();
  received_ = 0;
  ground_.reset();
  stance_.reset(reference_.has_value());
  stream_.reset();
  hist_original_.clear();
  hist_rough_.clear();
  hist_seed_.clear();
  hist_extra_.clear();
  hist_extra_valid_.clear();
  hist_xy_.clear();
  hist_score_.clear();
  hist_weak_.clear();
  hist_hands_.clear();
}

std::optional<solved_pose_t> primitive_motion_solver::try_step(const tracked_observation_t& obs) {
  // A newly acquired track must not interpolate against the lost track's history.
  if (track_id_ && *track_id_ != obs.track_id) clear_history();
  if (!track_id_) {
    if (!std::all_of(obs.body_3d_mm.begin(), obs.body_3d_mm.end(), is_finite_vec3))
      return std::nullopt;
    track_id_ = obs.track_id;
  }

  auto pose = solve_frame(obs);
  if (!pose.is_finite()) {
    clear_history();
    return std::nullopt;
  }
  if (!reference_) {
    reference_ = reference_t{stream_->heading, stream_->origin, stream_->scale};
  }
  return pose;
}

solved_pose_t primitive_motion_solver::solve_frame(const tracked_observation_t& obs) {
  ++received_;

  // Build temporal/spatial rough fallback for BA initialization.
  std::vector<std::array<Eigen::Vector3d, k_num_body_joints>> prev_plus_seed;
  const size_t keep_prev = std::min<size_t>(6, hist_original_.size());
  prev_plus_seed.reserve(keep_prev + 1);
  for (size_t i = hist_original_.size() - keep_prev; i < hist_original_.size(); ++i) {
    prev_plus_seed.push_back(hist_original_[i]);
  }
  prev_plus_seed.push_back(obs.body_3d_mm);
  const auto rough_win = fill_body_joints(prev_plus_seed);
  const auto approx = rough_win.back();

  // Merge Stargazer hand raw validity into extra_valid[11..52].
  std::array<bool, k_num_extra_keypoints> extra_valid_full = obs.extra_valid;
  for (int k = 0; k < k_num_hand_landmarks; ++k) {
    extra_valid_full[11 + k] = obs.left_hand.raw_valid[k];
    extra_valid_full[32 + k] = obs.right_hand.raw_valid[k];
  }

  append_history_deque(hist_original_, obs.body_3d_mm);
  append_history_deque(hist_rough_, approx);
  append_history_deque(hist_seed_, obs.body_3d_mm);
  append_history_deque(hist_extra_, obs.extra_3d_mm);
  append_history_deque(hist_extra_valid_, extra_valid_full);
  append_history_deque(hist_xy_, obs.corrected_body_uv);
  append_history_deque(hist_score_, obs.corrected_body_score);
  append_history_deque(hist_weak_, obs.weak_body_pairs);
  append_history_deque(hist_hands_,
                       std::array<hand_primitive3d_t, 2>{obs.left_hand, obs.right_hand});

  const size_t T = hist_seed_.size();

  // Build BA initial trajectories: use rough fill if a joint is missing across the entire window.
  std::vector<std::array<bool, k_num_body_joints>> missing(T);
  std::array<bool, k_num_body_joints> all_missing;
  all_missing.fill(true);
  for (size_t t = 0; t < T; ++t) {
    for (int j = 0; j < k_num_body_joints; ++j) {
      missing[t][j] = !is_finite_vec3(hist_seed_[t][j]);
      if (!missing[t][j]) all_missing[j] = false;
    }
  }

  std::vector<std::array<Eigen::Vector3d, k_num_body_joints>> initial(T);
  for (size_t t = 0; t < T; ++t) {
    for (int j = 0; j < k_num_body_joints; ++j) {
      initial[t][j] = all_missing[j] ? hist_rough_[t][j] : hist_seed_[t][j];
    }
  }

  std::vector<std::vector<std::array<Eigen::Vector2d, k_num_body_joints>>> xy_vec(hist_xy_.begin(),
                                                                                  hist_xy_.end());
  std::vector<std::vector<std::array<double, k_num_body_joints>>> score_vec(hist_score_.begin(),
                                                                            hist_score_.end());

  // 16-frame causal banded bundle adjustment + ground protection.
  auto xyz = fit_body_banded(cameras_, xy_vec, score_vec, initial, 4);
  const size_t offset = (received_ >= T) ? (received_ - T) : 0;
  ground_.apply(xyz, T - 1, T);

  // Smooth extra keypoints and fill missing face/foot landmarks from body joints.
  std::vector<std::array<Eigen::Vector3d, k_num_extra_keypoints>> extra_vec(hist_extra_.begin(),
                                                                            hist_extra_.end());
  auto aux = robust_time_points<k_num_extra_keypoints>(extra_vec, 60.0, 0.95);
  for (size_t t = 0; t < T; ++t) {
    const Eigen::Vector3d head_ref =
        0.5 * (xyz[t][0] + xyz[t][6]) + Eigen::Vector3d(0.0, -210.0, 0.0);
    for (int k = 0; k < 5; ++k) {
      if (!is_finite_vec3(aux[t][k])) aux[t][k] = head_ref;
    }
    for (int k = 5; k < 8; ++k) {
      if (!is_finite_vec3(aux[t][k])) aux[t][k] = xyz[t][5];
    }
    for (int k = 8; k < 11; ++k) {
      if (!is_finite_vec3(aux[t][k])) aux[t][k] = xyz[t][11];
    }
  }

  if (!stream_) {
    stream_ = std::make_unique<continuity_state_t>(rig_, xyz, smoothing_);
    if (reference_) {
      stream_->heading = reference_->heading;
      stream_->origin = reference_->origin;
      stream_->scale = reference_->scale;
      stream_->has_origin = true;
    }
  }
  stream_->offset = offset;
  stream_->start = T - 1;
  stream_->stop = T;

  const Eigen::Matrix3d& heading = stream_->heading;
  std::vector<std::array<Eigen::Vector3d, 12>> b_canon(T);
  std::vector<compact_extra_t> e_compact(T);
  for (size_t t = 0; t < T; ++t) {
    for (int j = 0; j < 12; ++j) {
      b_canon[t][j] = heading * solver_mm_to_canon_m(xyz[t][j]);
    }
    for (int k = 0; k < 11; ++k) {
      e_compact[t][k] = heading * solver_mm_to_canon_m(aux[t][k]);
    }
    constexpr std::array<int, 5> hand_pick = {0, 5, 9, 17, 12};
    for (int s = 0; s < 2; ++s) {
      const int src_off = (s == 0) ? 11 : 32;
      const int dst_off = 11 + 5 * s;
      const int jw = 2 + 6 * s;
      for (int p = 0; p < 5; ++p) {
        const auto& pt = aux[t][src_off + hand_pick[p]];
        e_compact[t][dst_off + p] =
            is_finite_vec3(pt) ? (heading * solver_mm_to_canon_m(pt)) : b_canon[t][jw];
      }
    }
  }

  std::vector<std::array<bool, 12>> weak_or_miss(T);
  std::vector<std::array<bool, 53>> extra_valid_vec(hist_extra_valid_.begin(),
                                                    hist_extra_valid_.end());
  for (size_t t = 0; t < T; ++t) {
    for (int j = 0; j < 12; ++j) {
      weak_or_miss[t][j] = hist_weak_[t][j] || missing[t][j];
    }
  }

  auto world = solve_torso(rig_, b_canon, e_compact);
  std::vector<std::vector<Eigen::Matrix3d>> local(
      T, std::vector<Eigen::Matrix3d>(rig_.num_nodes(), Eigen::Matrix3d::Identity()));
  solve_arms(rig_, b_canon, e_compact, world, local);
  auto leg_res = solve_legs(rig_, b_canon, e_compact, world, weak_or_miss, extra_valid_vec,
                            *stream_, refined_);
  auto wrists_hips = apply_hand_targets(rig_, b_canon, e_compact, world, refined_);

  std::vector<std::array<hand_primitive3d_t, 2>> hand_vec(hist_hands_.begin(), hist_hands_.end());
  transfer_hands(rig_, world, local, heading, xyz, hand_vec, stream_->start, stream_->stop,
                 stream_->hands);
  clear_fingers(rig_, world, local, refined_);
  apply_secondary(rig_, world, local, leg_res.root, wrists_hips, refined_);

  if (stream_->upper) {
    stream_->upper->update(world, local.back(), b_canon.back());
  }

  // Convert solved world rotations to parent-local rotations (walking past intermediate
  // non-humanoid nodes that keep identity local rotation).
  const auto& parents = rig_.parents();
  for (const auto& [k, rots] : world) {
    int p = parents[static_cast<size_t>(k)];
    auto pit = world.end();
    while (p >= 0) {
      pit = world.find(p);
      if (pit != world.end()) break;
      p = parents[static_cast<size_t>(p)];
    }
    for (size_t t = 0; t < T; ++t) {
      const Eigen::Matrix3d p_rot =
          (pit != world.end()) ? pit->second[t] : Eigen::Matrix3d::Identity();
      local[t][static_cast<size_t>(k)] = p_rot.transpose() * rots[t];
    }
  }

  // Causal two-leg stance IK + LegFilter on current frame.
  stance_.update(local.back(), leg_res.root.back(), b_canon.back(), leg_res.lock.back(),
                 leg_res.pivot.back(), leg_res.scale);
  for (int s = 0; s < 2; ++s) {
    leg_res.lock.back()[s] = leg_res.lock.back()[s] && stance_.grounded()[s];
    leg_res.pivot.back()[s] = leg_res.pivot.back()[s] && stance_.grounded()[s];
  }

  // Skirt hem response to forward waist lean.
  if (!rig_.idx().skirt_hem.empty()) {
    const Eigen::Matrix3d& hip_l = local.back()[static_cast<size_t>(rig_.idx().hips)];
    const double lean = std::max(0.0, std::atan2(hip_l(1, 2), hip_l(1, 1)));
    for (int nid : rig_.idx().skirt_hem) {
      const double back =
          std::clamp(0.5 + 7.0 * rig_.bind()[static_cast<size_t>(nid)].z(), 0.0, 1.0);
      local.back()[static_cast<size_t>(nid)] =
          axis_angle_rot(k_axis_x, 0.82 * lean * back) * local.back()[static_cast<size_t>(nid)];
    }
  }

  stream_->clear_floor(rig_, local, leg_res.root);

  solved_pose_t out;
  out.frame_number = obs.frame_number;
  out.timestamp_us = obs.timestamp_us;
  out.local_rot = std::move(local.back());
  out.root_pos = leg_res.root.back();
  out.blink = stream_->blink_at(static_cast<double>(T - 1) / k_fps);
  out.xyz_mm = xyz.back();
  out.body_canon_m = b_canon.back();
  out.missing = missing.back();
  out.lock = leg_res.lock.back();
  out.pivot = leg_res.pivot.back();
  out.heading = heading;
  out.scale = leg_res.scale;
  return out;
}

}  // namespace marionette::pose_estimation
