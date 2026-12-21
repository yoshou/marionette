#include "hand_transfer.hpp"

#include <algorithm>
#include <cmath>

#include "so3_utils.hpp"

namespace marionette::pose_estimation {

using namespace marionette::core;

namespace {

constexpr std::array<int, 4> k_finger_bases = {5, 9, 13, 17};

Eigen::Matrix3d palm_frame(const std::array<Eigen::Vector3d, k_num_hand_landmarks>& x, int side) {
  const double sign = (side == 0) ? -1.0 : 1.0;
  const Eigen::Vector3d base_mean = 0.25 * (x[5] + x[9] + x[13] + x[17]);
  const Eigen::Vector3d u = unit_vec(base_mean - x[0]);
  const Eigen::Vector3d across = (x[17] - x[5]) + 0.4 * (x[13] - x[9]);
  const Eigen::Vector3d w = unit_vec(perp_vec(across, u));
  Eigen::Matrix3d R;
  R.col(0) = u;
  R.col(1) = w.cross(u) * sign;
  R.col(2) = w;
  return R;
}

Eigen::Vector3d bounded_turn(const Eigen::Vector3d& v, double limit) {
  const double n = v.norm();
  if (n <= limit) return v;
  return v * (limit / std::max(n, 1e-9));
}

double pitch_angle(const Eigen::Vector3d& v) { return std::atan2(-v.y(), std::max(v.x(), 1e-5)); }

}  // namespace

void transfer_hands(
    const vrm_rig& rig, std::map<int, std::vector<Eigen::Matrix3d>>& world,
    std::vector<std::vector<Eigen::Matrix3d>>& local, const Eigen::Matrix3d& heading,
    const std::vector<std::array<Eigen::Vector3d, k_num_body_joints>>& body_solver_mm,
    const std::vector<std::array<hand_primitive3d_t, 2>>& hand_hist, size_t start, size_t stop,
    hand_transfer_state_t& state) {
  const size_t T = hand_hist.size();
  if (T == 0) return;

  const auto& idx = rig.idx();
  const std::array<int, 2> wrist_ids = {idx.hand[0], idx.hand[1]};
  if (wrist_ids[0] < 0 || wrist_ids[1] < 0) return;

  using q_frame_t = std::array<std::array<Eigen::Matrix<double, 9, 1>, 6>, 2>;
  std::vector<q_frame_t> q(T);
  std::vector<std::array<Eigen::Matrix3d, 2>> base_rot(T);
  std::vector<std::array<std::array<double, 6>, 2>> conf(T);
  std::vector<std::array<bool, 2>> absent(T);

  for (size_t t = 0; t < T; ++t) {
    for (int side = 0; side < 2; ++side) {
      const double sign = (side == 0) ? -1.0 : 1.0;
      const auto& hp = hand_hist[t][side];

      // Convert hand landmarks into canon + heading frame.
      std::array<Eigen::Vector3d, k_num_hand_landmarks> pose;
      for (int k = 0; k < k_num_hand_landmarks; ++k) {
        pose[k] = heading * solver_mm_to_canon_m(hp.landmarks_mm[k]);
      }

      const Eigen::Matrix3d R = palm_frame(pose, side);
      Eigen::Matrix3d target = R;
      target.col(0) *= sign;
      const Eigen::Matrix3d base = world[wrist_ids[side]][t];
      base_rot[t][side] = base;
      if (target.determinant() < 0.95) {
        target = base;
      }

      for (int slot = 0; slot < 6; ++slot) q[t][side][slot].setZero();

      // Slot 0: wrist adjustment rotation vector.
      const Eigen::Vector3d adjust = bounded_turn(log_so3(base.transpose() * target), 1.30);
      q[t][side][0].head<3>() = adjust;

      // Local landmarks in palm coordinates.
      std::array<Eigen::Vector3d, k_num_hand_landmarks> loc;
      for (int k = 0; k < k_num_hand_landmarks; ++k) {
        loc[k] = R.transpose() * (pose[k] - pose[0]);
      }

      // Slots 2..5: Index, Middle, Ring, Little (spread, mcp, pip, dip).
      std::array<double, 4> spread{}, mcp{}, pip{}, dip{};
      for (int fi = 0; fi < 4; ++fi) {
        const int d = fi + 1;
        const int b0 = k_finger_bases[fi];
        const Eigen::Vector3d seg0 = loc[b0 + 1] - loc[b0];
        const Eigen::Vector3d tip = loc[b0 + 3] - loc[b0];

        pip[fi] = std::clamp(hp.flexion_deg[d].x() * M_PI / 180.0, 0.0, 1.94);
        const double dip_raw = hp.flexion_deg[d].y() * M_PI / 180.0;
        dip[fi] = std::clamp(0.72 * dip_raw + 0.28 * 0.64 * pip[fi], 0.0, 1.35);

        const double l0 = rig.finger_segment_bind(side, d, 0).norm();
        const double l1 = rig.finger_segment_bind(side, d, 1).norm();
        const double l2 = rig.finger_segment_bind(side, d, 2).norm();
        const double th1 = pip[fi];
        const double th2 = pip[fi] + dip[fi];
        const double chord = std::atan2(l1 * std::sin(th1) + l2 * std::sin(th2),
                                        l0 + l1 * std::cos(th1) + l2 * std::cos(th2));

        mcp[fi] =
            std::clamp(0.58 * pitch_angle(seg0) + 0.42 * (pitch_angle(tip) - chord), -0.20, 1.55);
        const Eigen::Vector3d width = 0.65 * seg0 + 0.35 * tip;
        spread[fi] = std::clamp(std::atan2(width.z(), std::max(width.x(), 0.012)), -0.42, 0.42);
      }
      for (int fi = 0; fi < 3; ++fi) {
        const double excess = std::max(spread[fi] - spread[fi + 1] - 0.145, 0.0) * 0.5;
        spread[fi] -= excess;
        spread[fi + 1] += excess;
      }
      for (int fi = 0; fi < 4; ++fi) {
        q[t][side][2 + fi](0) = spread[fi];
        q[t][side][2 + fi](1) = mcp[fi];
        q[t][side][2 + fi](2) = pip[fi];
        q[t][side][2 + fi](3) = dip[fi];
      }

      // Slot 1: Thumb oblique 3-segment rotation vectors (9 scalars).
      for (int j = 0; j < 3; ++j) {
        Eigen::Vector3d seg = loc[2 + j] - loc[1 + j];
        seg.x() *= sign;
        const Eigen::Vector3d rest_seg = rig.finger_segment_bind(side, 0, j);
        const Eigen::Vector3d rv = bounded_turn(log_so3(arc_rot(rest_seg, seg)), 1.35);
        q[t][side][1].segment<3>(3 * j) = rv;
      }

      // Confidence & absence flags.
      double c_mean = 0.0;
      for (int d = 0; d < 5; ++d) {
        c_mean += 0.2 * hp.digit_confidence[d];
        conf[t][side][1 + d] = hp.digit_confidence[d];
      }
      conf[t][side][0] = c_mean;

      bool any_valid = false;
      for (int k = 0; k < k_num_hand_landmarks; ++k) {
        if (hp.raw_valid[k]) {
          any_valid = true;
          break;
        }
      }
      absent[t][side] = !any_valid;
    }
  }

  // Causal fill_missing_pose().
  q_frame_t rest;
  for (int side = 0; side < 2; ++side) {
    for (int slot = 0; slot < 6; ++slot) rest[side][slot].setZero();
    for (int fi = 0; fi < 4; ++fi) {
      rest[side][2 + fi](1) = 0.16;
      rest[side][2 + fi](2) = 0.31;
      rest[side][2 + fi](3) = 0.17;
    }
  }

  q_frame_t last_q = rest;
  std::array<std::array<int, 6>, 2> age{};
  for (auto& row : age) row.fill(0);
  if (state.has_hand_state) {
    last_q = state.last_q;
    age = state.hand_age;
    if (start > 0 && !state.q_history.empty()) {
      const size_t avail = std::min(start, state.q_history.size());
      for (size_t k = 0; k < avail; ++k) {
        q[start - avail + k] = state.q_history[state.q_history.size() - avail + k];
      }
    }
  }

  for (size_t t = start; t < T; ++t) {
    for (int side = 0; side < 2; ++side) {
      const double decay = absent[t][side] ? 0.038 : 0.095;
      for (int slot = 0; slot < 6; ++slot) {
        const bool good = conf[t][side][slot] > 0.22;
        age[side][slot] = good ? 0 : (age[side][slot] + 1);
        if (!good) {
          const double rate = (age[side][slot] <= 5) ? 0.0 : decay;
          q[t][side][slot] = last_q[side][slot] + rate * (rest[side][slot] - last_q[side][slot]);
        }
        last_q[side][slot] = q[t][side][slot];
      }
    }
    if (t + 1 == stop) {
      state.has_hand_state = true;
      state.last_q = last_q;
      state.hand_age = age;
      state.q_history.assign(q.begin(), q.begin() + static_cast<ptrdiff_t>(stop));
    }
  }

  // Apply wrist adjustments and carry() occluded wrists with the forearm.
  std::vector<std::array<Eigen::Matrix3d, 2>> wrist(T);
  std::vector<std::array<Eigen::Vector3d, 2>> arm(T);
  bool any_missing = false;
  for (size_t t = 0; t < T; ++t) {
    for (int side = 0; side < 2; ++side) {
      wrist[t][side] = base_rot[t][side] * exp_so3(0.92 * q[t][side][0].head<3>());
      const int je = (side == 0) ? 1 : 7;
      const int jw = (side == 0) ? 2 : 8;
      arm[t][side] = heading * solver_mm_to_canon_m(body_solver_mm[t][jw] - body_solver_mm[t][je]);
      if (absent[t][side]) any_missing = true;
    }
  }

  std::array<Eigen::Matrix3d, 2> last_w = wrist[0];
  std::array<Eigen::Vector3d, 2> prev_arm = arm[0];
  std::array<int, 2> p_age = {0, 0};
  if (state.has_palm_state) {
    last_w = state.last_wrist;
    prev_arm = state.last_arm;
    p_age = state.palm_age;
    if (start > 0 && !state.wrist_history.empty()) {
      const size_t avail = std::min(start, state.wrist_history.size());
      for (size_t k = 0; k < avail; ++k) {
        const size_t dst = start - avail + k;
        const size_t src = state.wrist_history.size() - avail + k;
        for (int side = 0; side < 2; ++side) {
          if (absent[dst][side]) {
            wrist[dst][side] = state.wrist_history[src][side];
          }
        }
      }
    }
  }

  if (!any_missing) {
    if (stop > 0) {
      state.has_palm_state = true;
      state.last_wrist = wrist[stop - 1];
      state.last_arm = arm[stop - 1];
      state.palm_age = {0, 0};
      state.wrist_history.assign(wrist.begin(), wrist.begin() + static_cast<ptrdiff_t>(stop));
    }
  } else {
    for (size_t t = start; t < T; ++t) {
      for (int side = 0; side < 2; ++side) {
        p_age[side] = absent[t][side] ? (p_age[side] + 1) : 0;
        if (absent[t][side]) {
          const Eigen::Matrix3d carried = arc_rot(prev_arm[side], arm[t][side]) * last_w[side];
          const double w_blend =
              std::clamp((static_cast<double>(p_age[side]) - 5.0) * 0.006, 0.0, 0.10);
          const Eigen::Vector3d step = log_so3(carried.transpose() * wrist[t][side]);
          wrist[t][side] = carried * exp_so3(step * w_blend);
        }
        last_w[side] = wrist[t][side];
        prev_arm[side] = arm[t][side];
      }
      if (t + 1 == stop) {
        state.has_palm_state = true;
        state.last_wrist = last_w;
        state.last_arm = prev_arm;
        state.palm_age = p_age;
        state.wrist_history.assign(wrist.begin(), wrist.begin() + static_cast<ptrdiff_t>(stop));
      }
    }
  }

  for (size_t t = 0; t < T; ++t) {
    world[wrist_ids[0]][t] = wrist[t][0];
    world[wrist_ids[1]][t] = wrist[t][1];
  }

  // Write local rotations for all 30 finger joints (cancelling bind-pose cant on fingers 1..4).
  for (int side = 0; side < 2; ++side) {
    const double sign = (side == 0) ? -1.0 : 1.0;
    const Eigen::Vector3d straight(sign, 0.0, 0.0);

    // Precompute bind-cant reset rotations for fingers 1..4.
    std::array<std::array<Eigen::Matrix3d, 3>, 4> reset_rot;
    for (int fi = 0; fi < 4; ++fi) {
      for (int j = 0; j < 3; ++j) {
        reset_rot[fi][j] = arc_rot(rig.finger_segment_bind(side, fi + 1, j), straight);
      }
    }

    for (size_t t = 0; t < T; ++t) {
      // Thumb (d = 0).
      std::array<Eigen::Matrix3d, 3> abs_thumb;
      for (int j = 0; j < 3; ++j) {
        abs_thumb[j] = exp_so3(q[t][side][1].segment<3>(3 * j));
      }
      for (int j = 0; j < 3; ++j) {
        const int nid = idx.fingers[side][0][j];
        if (nid >= 0) {
          local[t][static_cast<size_t>(nid)] =
              (j == 0) ? abs_thumb[0] : (abs_thumb[j - 1].transpose() * abs_thumb[j]);
        }
      }

      // Index, Middle, Ring, Little (d = 1..4).
      for (int fi = 0; fi < 4; ++fi) {
        const double sp = q[t][side][2 + fi](0);
        const double m = q[t][side][2 + fi](1);
        const double p = q[t][side][2 + fi](2);
        const double d_ang = q[t][side][2 + fi](3);
        const std::array<double, 3> curls = {m, m + p, m + p + d_ang};

        const Eigen::Matrix3d r_spread = axis_angle_rot(-k_axis_y, sign * sp);
        std::array<Eigen::Matrix3d, 3> abs_f;
        for (int j = 0; j < 3; ++j) {
          abs_f[j] = r_spread * axis_angle_rot(-k_axis_z, sign * curls[j]) * reset_rot[fi][j];
        }
        for (int j = 0; j < 3; ++j) {
          const int nid = idx.fingers[side][fi + 1][j];
          if (nid >= 0) {
            local[t][static_cast<size_t>(nid)] =
                (j == 0) ? abs_f[0] : (abs_f[j - 1].transpose() * abs_f[j]);
          }
        }
      }
    }
  }
}

}  // namespace marionette::pose_estimation
