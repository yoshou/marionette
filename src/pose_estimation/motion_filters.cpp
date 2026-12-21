#include "motion_filters.hpp"

#include <algorithm>
#include <cmath>

#include "so3_utils.hpp"

namespace marionette::pose_estimation {

using namespace marionette::core;

namespace {
const Eigen::Matrix<double, 12, 1> k_innovation_limit =
    (Eigen::Matrix<double, 12, 1>() << 0.095, 0.095, 0.095, 0.24, 0.15, 0.15, 0.15, 0.15, 0.15,
     0.15, 0.32, 0.32)
        .finished();
}  // namespace

void leg_filter::reset() {
  initialized_ = false;
  has_anchor_ = false;
}

void leg_filter::track(state_vec_t& q, const state_vec_t& source, Eigen::Matrix3d& pelvis,
                       angles_mat_t& angles, const std::array<bool, 2>& flat,
                       const Eigen::Vector2d& ratio) {
  if (initialized_) {
    const state_vec_t motion = source - source_;
    const state_vec_t trend = 0.5 * (source - older_);

    Eigen::Vector2d foot_act;
    for (int s = 0; s < 2; ++s) {
      const Eigen::Vector3d step_s = trend.segment<3>(4 + 3 * s);
      foot_act(s) = smoothstep_response(k_fps * step_s.norm(), 0.46, 1.9);
    }

    bend_speed_ = 0.6 * bend_speed_ + 0.4 * trend.segment<2>(10);
    Eigen::Vector2d knee_act;
    for (int s = 0; s < 2; ++s) {
      const double spd = std::max(std::abs(trend(10 + s)), 1.75 * std::abs(bend_speed_(s)));
      knee_act(s) = smoothstep_response(k_fps * spd, 1.3, 4.0);
    }
    const double center_act = smoothstep_response(k_fps * trend.segment<3>(0).norm(), 0.35, 1.05);

    Eigen::Matrix<double, 5, 1> active;
    active << center_act, foot_act(0), foot_act(1), knee_act(0), knee_act(1);
    activity_ = active.cwiseMax(0.82 * activity_);

    Eigen::Vector2d reliability;
    for (int s = 0; s < 2; ++s) {
      const double dr = std::max(std::abs(ratio(s) - 1.0), std::abs(ratio(s) - ratio_(s)));
      reliability(s) = 1.0 - smoothstep_response(dr, 0.05, 0.16);
    }

    const Eigen::Vector2d foot = activity_.segment<2>(1).cwiseProduct(reliability);
    const Eigen::Vector2d knee = activity_.segment<2>(3).cwiseProduct(reliability);
    const double center = std::max(activity_(0) * reliability.maxCoeff(), knee.minCoeff());

    state_vec_t drive;
    drive << center, center, center, 0.0, foot(0), foot(0), foot(0), foot(1), foot(1), foot(1),
        knee(0), knee(1);
    const state_vec_t gain = state_vec_t::Constant(0.34) + 0.12 * drive;

    drive.segment<6>(4) *= 0.16;
    drive.segment<3>(0) *= 0.48;
    drive.segment<2>(10) *= 0.94;

    state_vec_t guide = drive.cwiseProduct(0.5 * (motion + trend));
    for (int s = 0; s < 2; ++s) {
      Eigen::Vector3d st = guide.segment<3>(4 + 3 * s);
      const double n = st.norm();
      if (n > 0.032) {
        guide.segment<3>(4 + 3 * s) = st * (0.032 / std::max(n, 1e-9));
      }
    }

    const state_vec_t one_minus_drive = state_vec_t::Ones() - drive;
    const state_vec_t pred = first_ + one_minus_drive.cwiseProduct(velocity_) + guide;
    state_vec_t err = q - pred;

    const double r_max = reliability.maxCoeff();
    state_vec_t confidence;
    confidence << r_max, r_max, r_max, r_max, reliability(0), reliability(0), reliability(0),
        reliability(1), reliability(1), reliability(1), reliability(0), reliability(1);
    const state_vec_t clipped_err = err.cwiseMax(-k_innovation_limit).cwiseMin(k_innovation_limit);
    err += (state_vec_t::Ones() - confidence).cwiseProduct(clipped_err - err);

    velocity_ = (0.75 * velocity_ + 0.16 * err).cwiseProduct(one_minus_drive);
    first_ = pred + gain.cwiseProduct(err);

    const state_vec_t out = second_ + guide + one_minus_drive.cwiseProduct(slope_);
    const state_vec_t err2 = first_ - out;
    slope_ = (0.74 * slope_ + 0.16 * err2).cwiseProduct(one_minus_drive);
    q = out + (state_vec_t::Constant(0.35) + 0.15 * drive).cwiseProduct(err2);

    const Eigen::Vector3d turn = log_so3(pelvis_.transpose() * pelvis);
    pelvis = pelvis_ * exp_so3((0.21 + 0.24 * center) * turn);

    angles_mat_t diff = angles - angles_;
    diff(0, 0) = wrap_angle(diff(0, 0));
    diff(1, 0) = wrap_angle(diff(1, 0));

    angles_mat_t ag;
    for (int s = 0; s < 2; ++s) {
      ag(s, 0) = 0.29 + 0.18 * foot(s);
      ag(s, 1) = 0.14 + 0.08 * foot(s);
      ag(s, 2) = 0.18 + 0.08 * knee(s);
    }
    angles_mat_t step = ag.cwiseProduct(diff);
    for (int s = 0; s < 2; ++s) {
      if (flat[s]) {
        step(s, 0) = std::clamp(0.15 * diff(s, 0), -0.055, 0.055);
      }
      step(s, 0) = std::clamp(step(s, 0), -0.24, 0.24);
    }
    angles = angles_ + step;
    for (int s = 0; s < 2; ++s) {
      if (flat[s]) {
        angles(s, 1) *= 0.75;
      }
    }
  } else {
    activity_.setZero();
    bend_speed_.setZero();
    velocity_.setZero();
    slope_.setZero();
    first_ = q;
    source_ = source;
    initialized_ = true;
  }

  second_ = q;
  older_ = source_;
  source_ = source;
  angles_ = angles;
  pelvis_ = pelvis;
  ratio_ = ratio;
}

void leg_filter::constrain(state_vec_t& q, const Eigen::Vector2d& low,
                           const std::array<Eigen::Vector3d, 2>& lever,
                           const std::array<bool, 2>& grounded, const std::array<bool, 2>& held) {
  std::array<Eigen::Vector3d, 2> ankle = {q.segment<3>(4), q.segment<3>(7)};
  if (has_anchor_) {
    for (int s = 0; s < 2; ++s) {
      if (held[s]) {
        ankle[s].x() = anchor_[s].x() - lever[s].x();
        ankle[s].z() = anchor_[s].z() - lever[s].z();
      }
    }
  }
  for (int s = 0; s < 2; ++s) {
    ankle[s].y() = std::max(ankle[s].y(), low(s));
  }
  if (grounded[0] || grounded[1]) {
    const double g0 = grounded[0] ? (ankle[0].y() - low(0)) : 1e9;
    const double g1 = grounded[1] ? (ankle[1].y() - low(1)) : 1e9;
    const int first_s = (g0 <= g1) ? 0 : 1;
    ankle[first_s].y() = std::max(low(first_s), ankle[first_s].y() - 0.006);
  }
  for (int s = 0; s < 2; ++s) {
    if (grounded[s]) {
      ankle[s].y() = std::min(ankle[s].y(), low(s) + 0.060);
    }
    anchor_[s] = ankle[s] + lever[s];
    q.segment<3>(4 + 3 * s) = ankle[s];
    if (grounded[s]) {
      first_(4 + 3 * s + 0) = ankle[s].x();
      first_(4 + 3 * s + 2) = ankle[s].z();
      velocity_.segment<3>(4 + 3 * s).setZero();
      second_.segment<3>(4 + 3 * s) = ankle[s];
      slope_.segment<3>(4 + 3 * s).setZero();
    }
  }
  has_anchor_ = true;
  const double min_b = 2.0 * M_PI / 180.0;
  const double max_b = 170.0 * M_PI / 180.0;
  q(10) = std::clamp(q(10), min_b, max_b);
  q(11) = std::clamp(q(11), min_b, max_b);
}

upper_filter::upper_filter(const vrm_rig& rig) {
  const auto& idx = rig.idx();
  for (int nid : idx.spine_chain) world_joints_.push_back(nid);
  for (int nid : idx.neck_head_chain) world_joints_.push_back(nid);
  torso_end_ = static_cast<int>(world_joints_.size());

  left_start_ = static_cast<int>(world_joints_.size());
  for (int nid : {idx.shoulder[0], idx.upper_arm[0], idx.lower_arm[0], idx.hand[0]}) {
    if (nid >= 0) world_joints_.push_back(nid);
  }
  right_start_ = static_cast<int>(world_joints_.size());
  for (int nid : {idx.shoulder[1], idx.upper_arm[1], idx.lower_arm[1], idx.hand[1]}) {
    if (nid >= 0) world_joints_.push_back(nid);
  }

  // Local finger joints (matching Alicia 53..73 and 119..139).
  for (int s = 0; s < 2; ++s) {
    // Include intermediate fingers base node if present between hand and proximal.
    const int hand = idx.hand[s];
    const int idx_prox = idx.fingers[s][1][0];
    if (hand >= 0 && idx_prox >= 0 && rig.parents()[static_cast<size_t>(idx_prox)] != hand) {
      const int base = rig.parents()[static_cast<size_t>(idx_prox)];
      if (base >= 0) local_ids_.push_back(base);
    }
    for (int d = 0; d < 5; ++d) {
      for (int j = 0; j < 4; ++j) {
        const int nid = idx.fingers[s][d][j];
        if (nid >= 0) local_ids_.push_back(nid);
      }
    }
  }
  finger_count_ = local_ids_.size();

  // Optional secondary skirt, hair, scarf, and frill nodes.
  for (int nid : idx.skirt_hem) local_ids_.push_back(nid);
  for (const auto& chain : idx.skirt_chains) {
    for (int nid : chain) local_ids_.push_back(nid);
  }
  for (const auto& chain : idx.hair_chains) {
    for (int nid : chain) local_ids_.push_back(nid);
  }
  for (const auto& chain : idx.scarf_chains) {
    for (int nid : chain) local_ids_.push_back(nid);
  }
  for (const auto& chain : idx.frill_chains) {
    for (int nid : chain) local_ids_.push_back(nid);
  }
}

void upper_filter::reset() {
  initialized_ = false;
  last_.clear();
  speed_.clear();
  activity_.setZero();
}

void upper_filter::update(std::map<int, std::vector<Eigen::Matrix3d>>& world,
                          std::vector<Eigen::Matrix3d>& last_local,
                          const std::array<Eigen::Vector3d, k_num_body_joints>& body_canon_m) {
  const size_t nw = world_joints_.size();
  const size_t nl = local_ids_.size();
  const size_t total = nw + nl;

  std::vector<Eigen::Matrix3d> current(total, Eigen::Matrix3d::Identity());
  for (size_t i = 0; i < nw; ++i) {
    auto it = world.find(world_joints_[i]);
    if (it != world.end() && !it->second.empty()) {
      current[i] = it->second.back();
    }
  }
  for (size_t i = 0; i < nl; ++i) {
    current[nw + i] = last_local[static_cast<size_t>(local_ids_[i])];
  }

  if (!initialized_) {
    last_ = current;
    before_ = body_canon_m;
    previous_ = body_canon_m;
    speed_.assign(total, Eigen::Vector3d::Zero());
    activity_.setZero();
    initialized_ = true;
    return;
  }

  std::array<Eigen::Vector3d, k_num_body_joints> velocity;
  for (int j = 0; j < k_num_body_joints; ++j) {
    velocity[j] = (body_canon_m[j] - before_[j]) * (k_fps * 0.5);
  }
  before_ = previous_;
  previous_ = body_canon_m;

  const Eigen::Vector3d arm_l = velocity[2] - velocity[0];
  const Eigen::Vector3d arm_r = velocity[8] - velocity[6];
  const double lean_max =
      std::max((velocity[0] - velocity[3]).norm(), (velocity[6] - velocity[9]).norm());

  const Eigen::Vector3d act(smoothstep_response(lean_max, 0.20, 1.0),
                            smoothstep_response(arm_l.norm(), 0.42, 1.9),
                            smoothstep_response(arm_r.norm(), 0.42, 1.9));
  activity_ = act.cwiseMax(0.72 * activity_);

  const double torso_a = activity_(0);
  const double left_a = activity_(1);
  const double right_a = activity_(2);

  std::vector<double> gain(total, 0.25);
  for (int i = 0; i < torso_end_; ++i) {
    gain[static_cast<size_t>(i)] = 0.28 + 0.39 * torso_a;
  }
  auto set_arm_gains = [&](int start, double arm_a) {
    for (int k = 0; k < 3 && static_cast<size_t>(start + k) < nw; ++k) {
      gain[static_cast<size_t>(start + k)] = 0.42 + 0.22 * std::max(arm_a, torso_a);
    }
    if (static_cast<size_t>(start + 3) < nw) {
      gain[static_cast<size_t>(start + 3)] = 0.24 + 0.36 * arm_a;
    }
  };
  set_arm_gains(left_start_, left_a);
  set_arm_gains(right_start_, right_a);

  for (size_t i = 0; i < finger_count_; ++i) {
    gain[nw + i] = 0.38;
  }
  for (size_t i = finger_count_; i < nl; ++i) {
    gain[nw + i] = 0.34;
  }

  for (size_t i = 0; i < total; ++i) {
    const Eigen::Vector3d dist = log_so3(last_[i].transpose() * current[i]);
    const Eigen::Vector3d residual = dist - speed_[i];
    Eigen::Vector3d step = speed_[i] + gain[i] * residual;

    speed_[i] = 0.72 * speed_[i] + 0.18 * residual;
    if (static_cast<int>(i) >= left_start_ && i < nw) {
      speed_[i] += 0.13 * residual;
    }
    if (i >= nw) {
      speed_[i] *= 0.6;
    }

    // Clamp isolated wrist IK flips without limiting arm swing.
    if (static_cast<int>(i) == left_start_ + 3 || static_cast<int>(i) == right_start_ + 3) {
      const double sn = step.norm();
      if (sn > 0.38) {
        step *= 0.38 / std::max(1e-8, sn);
      }
    }
    last_[i] = last_[i] * exp_so3(step);
  }

  for (size_t i = 0; i < nw; ++i) {
    auto it = world.find(world_joints_[i]);
    if (it != world.end() && !it->second.empty()) {
      it->second.back() = last_[i];
    }
  }
  for (size_t i = 0; i < nl; ++i) {
    last_local[static_cast<size_t>(local_ids_[i])] = last_[nw + i];
  }
}

}  // namespace marionette::pose_estimation
