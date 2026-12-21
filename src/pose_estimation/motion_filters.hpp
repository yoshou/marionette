#pragma once

#include <Eigen/Core>
#include <array>
#include <map>
#include <vector>

#include "pose_primitive.hpp"
#include "vrm_rig.hpp"

namespace marionette::pose_estimation {

// Causal adaptive filter for hip midpoint, pelvis roll, two ankles, two knee bend angles,
// pelvis orientation, and foot yaw/pitch/twist. Exact C++ port of mocap/smoothing.py:LegFilter.
class leg_filter {
 public:
  using state_vec_t = Eigen::Matrix<double, 12, 1>;
  using angles_mat_t = Eigen::Matrix<double, 2, 3>;  // [side][heading, pitch, twist]

  void reset();

  void track(state_vec_t& q, const state_vec_t& source, Eigen::Matrix3d& pelvis,
             angles_mat_t& angles, const std::array<bool, 2>& flat, const Eigen::Vector2d& ratio);

  void constrain(state_vec_t& q, const Eigen::Vector2d& low,
                 const std::array<Eigen::Vector3d, 2>& lever, const std::array<bool, 2>& grounded,
                 const std::array<bool, 2>& held);

 private:
  bool initialized_ = false;
  bool has_anchor_ = false;
  state_vec_t source_ = state_vec_t::Zero();
  state_vec_t older_ = state_vec_t::Zero();
  state_vec_t first_ = state_vec_t::Zero();
  state_vec_t second_ = state_vec_t::Zero();
  state_vec_t velocity_ = state_vec_t::Zero();
  state_vec_t slope_ = state_vec_t::Zero();
  Eigen::Matrix<double, 5, 1> activity_ = Eigen::Matrix<double, 5, 1>::Zero();
  Eigen::Vector2d bend_speed_ = Eigen::Vector2d::Zero();
  Eigen::Matrix3d pelvis_ = Eigen::Matrix3d::Identity();
  angles_mat_t angles_ = angles_mat_t::Zero();
  Eigen::Vector2d ratio_ = Eigen::Vector2d::Ones();
  std::array<Eigen::Vector3d, 2> anchor_ = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
};

// Causal SO(3) adaptive filter for upper-body world rotations and finger/accessory local rotations.
// Exact C++ port of mocap/smoothing.py:UpperFilter.
class upper_filter {
 public:
  explicit upper_filter(const vrm_rig& rig);

  void reset();

  void update(std::map<int, std::vector<Eigen::Matrix3d>>& world,
              std::vector<Eigen::Matrix3d>& last_local,
              const std::array<Eigen::Vector3d, core::k_num_body_joints>& body_canon_m);

 private:
  // Upper-body world joint list (spine..., neck..., head, L shoulder..hand, R shoulder..hand).
  std::vector<int> world_joints_;
  int torso_end_ = 0;    // [0, torso_end_) are spine + neck + head
  int left_start_ = 0;   // [left_start_, left_start_ + 4) are L shoulder..hand
  int right_start_ = 0;  // [right_start_, right_start_ + 4) are R shoulder..hand
  // Finger + optional accessory local node IDs.
  std::vector<int> local_ids_;
  size_t finger_count_ = 0;

  bool initialized_ = false;
  std::vector<Eigen::Matrix3d> last_;
  std::vector<Eigen::Vector3d> speed_;
  std::array<Eigen::Vector3d, core::k_num_body_joints> before_{};
  std::array<Eigen::Vector3d, core::k_num_body_joints> previous_{};
  Eigen::Vector3d activity_ = Eigen::Vector3d::Zero();
};

}  // namespace marionette::pose_estimation
