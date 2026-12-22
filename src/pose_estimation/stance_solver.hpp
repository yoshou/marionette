#pragma once

#include <Eigen/Core>
#include <array>
#include <memory>
#include <vector>

#include "motion_filters.hpp"
#include "pose_primitive.hpp"
#include "vrm_rig.hpp"

namespace marionette::pose_estimation {

// Causal two-leg IK with bone-length projection and optional adaptive LegFilter.
// Exact C++ port of mocap/stance.py:Stance.
class stance_solver {
 public:
  explicit stance_solver(const vrm_rig& rig, bool smoothing = true);

  void reset(bool keep_origin = false);

  void update(std::vector<Eigen::Matrix3d>& local, Eigen::Vector3d& root,
              const std::array<Eigen::Vector3d, core::k_num_body_joints>& body_canon_m,
              const std::array<bool, 2>& lock, const std::array<bool, 2>& pivot, double scale);

  const std::array<bool, 2>& grounded() const { return grounded_; }

 private:
  Eigen::Vector2d sole_height(const std::array<Eigen::Matrix3d, 2>& rot) const;

  leg_filter::state_vec_t project(const leg_filter::state_vec_t& target, const Eigen::Vector2d& low,
                                  const std::array<bool, 2>& grounded, const Eigen::Vector2d& trust,
                                  const Eigen::Matrix3d& pelvis) const;

  const vrm_rig& rig_;
  bool smoothing_ = true;
  std::unique_ptr<leg_filter> filter_;

  Eigen::Vector2d upper_ = Eigen::Vector2d::Zero();
  Eigen::Vector2d lower_ = Eigen::Vector2d::Zero();
  std::array<Eigen::Vector3d, 2> toes_{};
  Eigen::Vector3d offset_ = Eigen::Vector3d::Zero();
  double neutral_ = 0.085;

  bool has_origin_ = false;
  Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();
  bool has_anchor_ = false;
  std::array<Eigen::Vector3d, 2> anchor_{};
  std::array<bool, 2> flat_ = {false, false};
  Eigen::Vector2d flat_heading_ = Eigen::Vector2d::Zero();
  std::array<bool, 2> grounded_ = {false, false};
  std::array<int, 2> lost_ = {0, 0};
};

}  // namespace marionette::pose_estimation
