#pragma once

#include <Eigen/Core>
#include <array>
#include <optional>
#include <string>
#include <vector>

#include "pose_primitive.hpp"

namespace marionette::tracking {

struct person_track_state_t {
  int track_id = -1;
  int last_frame_idx = 0;
  Eigen::Vector3d pelvis_mm = Eigen::Vector3d::Zero();
  int ready_frames = 0;
  bool seen_with_primary = false;
};

// Solve rectangular minimum-cost linear sum assignment matching
// scipy.optimize.linear_sum_assignment.
std::vector<std::pair<int, int>> hungarian_assign(const Eigen::MatrixXd& cost);

// Count projected joint centers of each actor occluded by a nearer actor in `cam`.
std::vector<int> compute_actor_overlap_counts(
    const core::calibrated_camera_t& cam,
    const std::vector<std::array<Eigen::Vector3d, core::k_num_body_joints>>& bodies_mm);

class pose_primitive_tracker {
 public:
  explicit pose_primitive_tracker(std::vector<core::calibrated_camera_t> cameras, int max_gap = 10,
                                  std::string primary_camera_name = "");

  std::optional<core::tracked_observation_t> update(const core::pose_primitive_frame_t& frame);

  void reset();
  int primary_track_id() const { return primary_track_id_; }
  const std::vector<core::calibrated_camera_t>& cameras() const { return cameras_; }

 private:
  int select_primary_candidate(const std::vector<const core::person_primitive3d_t*>& persons,
                               const std::vector<size_t>& track_indices) const;
  core::tracked_observation_t pack_observation(const core::pose_primitive_frame_t& frame,
                                               const person_track_state_t& track,
                                               const core::person_primitive3d_t* person) const;

  std::vector<core::calibrated_camera_t> cameras_;
  int primary_cam_idx_ = 0;
  int max_gap_ = 10;
  int next_id_ = 0;
  int primary_track_id_ = -1;
  int frame_idx_ = 0;
  double primary_height_mm_ = 0.0;
  std::vector<person_track_state_t> tracks_;
};

}  // namespace marionette::tracking
