#pragma once

#include <Eigen/Core>
#include <array>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "banded_pose_ba.hpp"
#include "hand_transfer.hpp"
#include "motion_filters.hpp"
#include "pose_primitive.hpp"
#include "stance_solver.hpp"
#include "vrm_rig.hpp"

namespace marionette::pose_estimation {

// Per-frame output committed by primitive_motion_solver::step().
struct solved_pose_t {
  uint64_t frame_number = 0;
  int64_t timestamp_us = 0;
  std::vector<Eigen::Matrix3d> local_rot;  // [rig.num_nodes()] local 3x3 rotations
  Eigen::Vector3d root_pos = Eigen::Vector3d::Zero();
  double blink = 0.0;
  // Solved 12 body joints in solver Y-down mm (matching Python z["xyz"]).
  std::array<Eigen::Vector3d, core::k_num_body_joints> xyz_mm;
  // Canonical heading-aligned 12 body joints in metres (matching Python z["body"]).
  std::array<Eigen::Vector3d, core::k_num_body_joints> body_canon_m;
  std::array<bool, core::k_num_body_joints> missing{};
  std::array<bool, 2> lock = {false, false};
  std::array<bool, 2> pivot = {false, false};
  Eigen::Matrix3d heading = Eigen::Matrix3d::Identity();
  double scale = 1.0;

  bool is_finite() const;
  vrm_pose_frame_t to_vrm_frame() const { return {local_rot, root_pos, blink, timestamp_us}; }
};

// Persistent cross-window state matching mocap/stream.py:Continuity.
struct continuity_state_t {
  std::unique_ptr<upper_filter> upper;
  Eigen::Matrix3d heading = Eigen::Matrix3d::Identity();
  bool has_origin = false;
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  double scale = 1.0;

  std::array<bool, 2> has_yaw = {false, false};
  std::array<double, 2> yaw = {0.0, 0.0};
  std::array<bool, 2> has_turn_yaw = {false, false};
  std::array<double, 2> turn_yaw = {0.0, 0.0};
  std::array<bool, 2> has_tip = {false, false};
  std::array<Eigen::Vector3d, 2> tip = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
  std::array<bool, 2> has_foot = {false, false};
  std::array<Eigen::Vector3d, 2> foot = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};

  bool has_last_leg = false;
  std::array<Eigen::Matrix3d, 7> last_leg_rot{};
  double last_leg_height = 0.0;

  hand_transfer_state_t hands;

  size_t offset = 0;
  size_t start = 0;
  size_t stop = 0;

  continuity_state_t(
      const vrm_rig& rig,
      const std::vector<std::array<Eigen::Vector3d, core::k_num_body_joints>>& body_solver_mm,
      bool smoothing);

  void origin_scale(const Eigen::Vector3d& cand_origin, double cand_scale,
                    Eigen::Vector3d& out_origin, double& out_scale);
  double blink_at(double t_sec) const;
  std::vector<std::pair<int, int>> contact_runs(int side, const std::vector<Eigen::Vector3d>& ankle,
                                                std::vector<bool>& lock,
                                                const std::vector<bool>& pivot);
  void clear_floor(const vrm_rig& rig, std::vector<std::vector<Eigen::Matrix3d>>& local,
                   std::vector<Eigen::Vector3d>& root);
  void follow_turn(int side, std::vector<double>& yaw_vec, const std::vector<bool>& lock,
                   const std::vector<bool>& pivot);
  void hold_yaw(int side, const std::vector<std::pair<int, int>>& runs,
                std::vector<double>& yaw_vec);
  void hold_tip(int side, const std::vector<std::pair<int, int>>& runs,
                std::vector<Eigen::Vector3d>& foot_vec, const std::vector<Eigen::Vector3d>& lever);
};

// Stateful causal solver consuming Stargazer + Tracker observations and producing VRM poses.
// Exact C++ port of scripts/sam3d_body/panoptic/marionette/solver.py:PrimitiveMotionSolver.
class primitive_motion_solver {
 public:
  primitive_motion_solver(std::vector<core::calibrated_camera_t> cameras, const vrm_rig& rig,
                          bool refined = true, bool smoothing = true);

  void reset();
  // Streaming callers can skip a frame while the solver waits for a valid reference.
  std::optional<solved_pose_t> try_step(const core::tracked_observation_t& obs);
  solved_pose_t step(const core::tracked_observation_t& obs) { return try_step(obs).value(); }

  size_t frames_received() const { return received_; }

 private:
  struct reference_t {
    Eigen::Matrix3d heading;
    Eigen::Vector3d origin;
    double scale;
  };
  std::optional<reference_t> reference_;
  std::optional<int> track_id_;
  void clear_history();
  solved_pose_t solve_frame(const core::tracked_observation_t& obs);

  std::vector<core::calibrated_camera_t> cameras_;
  const vrm_rig& rig_;
  bool refined_ = true;
  bool smoothing_ = true;
  size_t received_ = 0;

  optimization::ground_protector ground_;
  stance_solver stance_;
  std::unique_ptr<continuity_state_t> stream_;

  // Trailing sliding-window history buffers (length <= k_history_len = 16).
  std::deque<std::array<Eigen::Vector3d, core::k_num_body_joints>> hist_original_;
  std::deque<std::array<Eigen::Vector3d, core::k_num_body_joints>> hist_rough_;
  std::deque<std::array<Eigen::Vector3d, core::k_num_body_joints>> hist_seed_;
  std::deque<std::array<Eigen::Vector3d, core::k_num_extra_keypoints>> hist_extra_;
  std::deque<std::array<bool, core::k_num_extra_keypoints>> hist_extra_valid_;
  std::deque<std::vector<std::array<Eigen::Vector2d, core::k_num_body_joints>>> hist_xy_;
  std::deque<std::vector<std::array<double, core::k_num_body_joints>>> hist_score_;
  std::deque<std::array<bool, core::k_num_body_joints>> hist_weak_;
  std::deque<std::array<core::hand_primitive3d_t, 2>> hist_hands_;
};

}  // namespace marionette::pose_estimation
