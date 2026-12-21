#pragma once

#include <Eigen/Core>
#include <array>
#include <map>
#include <vector>

#include "pose_primitive.hpp"
#include "vrm_rig.hpp"

namespace marionette::pose_estimation {

// Persistent per-stream state for causal hand pose fallback and occluded wrist carry.
// Exact C++ port of mocap/hands.py:fill_missing_pose(), carry(), and transfer().
struct hand_transfer_state_t {
  bool has_hand_state = false;
  // [side][slot (0=wrist, 1=thumb, 2..5=index..little)][9 params]
  std::array<std::array<Eigen::Matrix<double, 9, 1>, 6>, 2> last_q{};
  std::array<std::array<int, 6>, 2> hand_age{};
  std::vector<std::array<std::array<Eigen::Matrix<double, 9, 1>, 6>, 2>> q_history;

  bool has_palm_state = false;
  std::array<Eigen::Matrix3d, 2> last_wrist = {Eigen::Matrix3d::Identity(),
                                               Eigen::Matrix3d::Identity()};
  std::array<Eigen::Vector3d, 2> last_arm = {Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitX()};
  std::array<int, 2> palm_age = {0, 0};
  std::vector<std::array<Eigen::Matrix3d, 2>> wrist_history;

  void reset() {
    has_hand_state = false;
    has_palm_state = false;
    q_history.clear();
    wrist_history.clear();
    palm_age = {0, 0};
  }
};

// Transfer denoised HandPrimitive3D metrics (from Stargazer) onto VRM wrist and 30 finger bones.
void transfer_hands(
    const vrm_rig& rig, std::map<int, std::vector<Eigen::Matrix3d>>& world,
    std::vector<std::vector<Eigen::Matrix3d>>& local, const Eigen::Matrix3d& heading,
    const std::vector<std::array<Eigen::Vector3d, core::k_num_body_joints>>& body_solver_mm,
    const std::vector<std::array<core::hand_primitive3d_t, 2>>& hand_hist, size_t start,
    size_t stop, hand_transfer_state_t& state);

}  // namespace marionette::pose_estimation
