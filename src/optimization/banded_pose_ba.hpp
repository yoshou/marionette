#pragma once

#include <Eigen/Core>
#include <array>
#include <vector>

#include "pose_primitive.hpp"

namespace marionette::optimization {

// 1D Gaussian smoothing matching scipy.ndimage.gaussian_filter1d(mode="nearest", truncate=4.0).
std::vector<double> gaussian_filter1d_nearest(const std::vector<double>& x, double sigma);

// Temporal outlier rejection + linear interpolation + Gaussian smoothing matching
// mocap/association.py:robust_time().
template <size_t N>
std::vector<std::array<Eigen::Vector3d, N>> robust_time_points(
    const std::vector<std::array<Eigen::Vector3d, N>>& raw, double threshold_mm = 75.0,
    double sigma = 1.2);

// Fill missing start-up limbs spatially from opposite/adjacent joints matching
// mocap/stream.py:fill_joints().
std::vector<std::array<Eigen::Vector3d, core::k_num_body_joints>> fill_body_joints(
    const std::vector<std::array<Eigen::Vector3d, core::k_num_body_joints>>& raw);

// Solve symmetric positive-definite lower-banded linear system A * x = b in-place.
// Storage matches LAPACK DPBSV / SciPy solveh_banded(lower=True):
//   ab has shape (kd + 1, n), where ab(i - j, j) = A(i, j) for 0 <= i - j <= kd.
bool solve_spd_banded_lower(Eigen::MatrixXd& ab, Eigen::VectorXd& b);

// Causal multi-view banded bundle adjustment (12 body joints over trailing window <= 16 frames).
// Exact C++ port of mocap/fit.py:fit(..., banded=True).
std::vector<std::array<Eigen::Vector3d, core::k_num_body_joints>> fit_body_banded(
    const std::vector<core::calibrated_camera_t>& cameras,
    const std::vector<std::vector<std::array<Eigen::Vector2d, core::k_num_body_joints>>>& uv_hist,
    const std::vector<std::vector<std::array<double, core::k_num_body_joints>>>& score_hist,
    const std::vector<std::array<Eigen::Vector3d, core::k_num_body_joints>>& initial_hist,
    int iterations = 4);

// Ground protection preventing collapsing shins in near-parallel camera views.
// Exact C++ port of mocap/stream.py:Ground.
class ground_protector {
 public:
  void reset();
  void apply(std::vector<std::array<Eigen::Vector3d, core::k_num_body_joints>>& x, size_t start,
             size_t stop);

 private:
  std::array<bool, 2> has_anchor_ = {false, false};
  std::array<std::array<Eigen::Vector3d, 3>, 2> anchors_{};
  // Past committed [left_knee(4), left_ankle(5), right_knee(10), right_ankle(11)].
  std::vector<std::array<Eigen::Vector3d, 4>> past_;
};

}  // namespace marionette::optimization
