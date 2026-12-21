#pragma once

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "sensor.pb.h"

namespace marionette::core {

constexpr double k_fps = 30000.0 / 1001.0;
constexpr int k_num_body_joints = 12;
constexpr int k_num_extra_keypoints = 53;
constexpr int k_num_active65 = 65;
constexpr int k_num_wholebody = 133;
constexpr int k_num_hand_landmarks = 21;
constexpr int k_num_hand_digits = 5;
constexpr int k_history_len = 16;

// Body joint mapping into COCO-WholeBody 133.
constexpr std::array<int, k_num_body_joints> k_body_rtm_indices = {
    5, 7, 9, 11, 13, 15, 6, 8, 10, 12, 14, 16,
};

// Extra keypoints [face(0..4), feet(17..22), left_hand(91..111), right_hand(112..132)].
constexpr std::array<int, k_num_extra_keypoints> k_extra_rtm_indices = {
    0,   1,   2,   3,   4,   17,  18,  19,  20,  21,  22,  91,  92,  93,  94,  95,  96,  97,
    98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115,
    116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
};

// Active 65 indices in COCO-WholeBody 133: [0..22, 91..132].
constexpr std::array<int, k_num_active65> k_active65_indices = {
    0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  16,
    17,  18,  19,  20,  21,  22,  91,  92,  93,  94,  95,  96,  97,  98,  99,  100, 101,
    102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118,
    119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
};

// Body indices inside active-65 layout (identical to COCO 0..22).
constexpr std::array<int, k_num_body_joints> k_body_active65_indices = {
    5, 7, 9, 11, 13, 15, 6, 8, 10, 12, 14, 16,
};

// Extra indices inside active-65 layout: [0..4, 17..22, 23..64].
constexpr std::array<int, k_num_extra_keypoints> k_extra_active65_indices = {
    0,  1,  2,  3,  4,  17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
};

// 12 body bone pairs for 16-frame banded BA and overlap evaluation.
constexpr std::array<std::pair<int, int>, 12> k_body_bones = {{
    {0, 1},
    {1, 2},
    {6, 7},
    {7, 8},
    {3, 4},
    {4, 5},
    {9, 10},
    {10, 11},
    {0, 6},
    {3, 9},
    {0, 3},
    {6, 9},
}};

inline double nan_d() { return std::numeric_limits<double>::quiet_NaN(); }

inline Eigen::Vector3d nan_vec3() { return Eigen::Vector3d(nan_d(), nan_d(), nan_d()); }

inline Eigen::Vector2d nan_vec2() { return Eigen::Vector2d(nan_d(), nan_d()); }

inline bool is_finite_vec3(const Eigen::Vector3d& v) {
  return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

inline bool is_finite_vec2(const Eigen::Vector2d& v) {
  return std::isfinite(v.x()) && std::isfinite(v.y());
}

// Proper rotation diag(1, -1, -1) mapping Stargazer Y-up metres -> solver Y-down mm.
inline Eigen::Vector3d yup_m_to_solver_mm(const Eigen::Vector3d& p_m) {
  return Eigen::Vector3d(p_m.x() * 1000.0, -p_m.y() * 1000.0, -p_m.z() * 1000.0);
}

inline Eigen::Vector3d solver_mm_to_yup_m(const Eigen::Vector3d& p_mm) {
  return Eigen::Vector3d(p_mm.x() * 0.001, -p_mm.y() * 0.001, -p_mm.z() * 0.001);
}

// Canonical rig frame in metres (Y-up, facing -Z): matches mocap/motion.py:canon().
inline Eigen::Vector3d solver_mm_to_canon_m(const Eigen::Vector3d& p_mm) {
  return Eigen::Vector3d(p_mm.z() * 0.001, -p_mm.y() * 0.001, p_mm.x() * 0.001);
}

struct calibrated_camera_t {
  std::string name;
  uint32_t width = 0;
  uint32_t height = 0;
  double pixel_scale = 1.0;  // 1080.0 / height
  Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();  // World (Y-down mm) -> camera optical frame
  Eigen::Vector3d t = Eigen::Vector3d::Zero();      // Translation in mm
  Eigen::Matrix<double, 3, 4> P = Eigen::Matrix<double, 3, 4>::Zero();
  std::array<double, 5> dist = {0.0, 0.0, 0.0, 0.0, 0.0};

  double depth(const Eigen::Vector3d& p_mm) const { return R.row(2).dot(p_mm) + t.z(); }

  Eigen::Vector2d project(const Eigen::Vector3d& p_mm) const {
    const Eigen::Vector3d y = P.leftCols<3>() * p_mm + P.col(3);
    const double z = std::max(1e-9, y.z());
    return Eigen::Vector2d(y.x() / z, y.y() / z);
  }
};

struct detection2d_t {
  std::array<double, 4> bbox = {0.0, 0.0, 0.0, 0.0};
  double bbox_score = 0.0;
  std::array<Eigen::Vector3d, k_num_wholebody> keypoints_133;
  bool undistorted = true;
  bool flip_tta_body = true;

  detection2d_t() {
    for (auto& kp : keypoints_133) {
      kp = Eigen::Vector3d(nan_d(), nan_d(), 0.0);
    }
  }
};

struct view_detections_t {
  uint32_t camera_index = 0;
  std::string camera_name;
  int64_t capture_timestamp_us = 0;
  float sync_delta_ms = 0.0f;
  bool dropped = false;
  std::vector<detection2d_t> detections;
};

struct source_ref_t {
  uint32_t camera_index = 0;
  uint32_t detection_index = 0;
  bool chain_consistent = true;
  std::array<Eigen::Vector2d, k_num_body_joints> corrected_body_uv;
  std::array<double, k_num_body_joints> corrected_body_score{};

  source_ref_t() {
    for (auto& uv : corrected_body_uv) {
      uv = nan_vec2();
    }
  }
};

struct hand_primitive3d_t {
  std::array<Eigen::Vector3d, k_num_hand_landmarks> landmarks_mm;
  std::array<Eigen::Vector2d, k_num_hand_digits> flexion_deg;
  std::array<double, k_num_hand_digits> digit_confidence{};
  std::array<bool, k_num_hand_digits> digit_inferred{};
  bool observed = false;
  std::array<bool, k_num_hand_landmarks> raw_valid{};

  hand_primitive3d_t() {
    for (auto& p : landmarks_mm) p = Eigen::Vector3d::Zero();
    for (auto& f : flexion_deg) f = Eigen::Vector2d::Zero();
    digit_inferred.fill(true);
    raw_valid.fill(false);
  }
};

struct person_primitive3d_t {
  Eigen::Vector3d pelvis_center_mm = Eigen::Vector3d::Zero();
  std::map<uint32_t, source_ref_t> sources;
  std::array<Eigen::Vector3d, k_num_body_joints> body_3d_mm;
  std::array<double, k_num_body_joints> body_conf{};
  std::array<Eigen::Vector3d, k_num_extra_keypoints> extra_3d_mm;
  std::array<bool, k_num_extra_keypoints> extra_valid{};
  std::array<bool, k_num_body_joints> weak_body_pairs{};
  bool body_bias_applied = false;
  hand_primitive3d_t left_hand;
  hand_primitive3d_t right_hand;

  person_primitive3d_t() {
    for (auto& p : body_3d_mm) p = nan_vec3();
    for (auto& p : extra_3d_mm) p = nan_vec3();
    extra_valid.fill(false);
    weak_body_pairs.fill(false);
  }
};

struct pose_primitive_frame_t {
  uint64_t frame_number = 0;
  int64_t timestamp_us = 0;
  uint64_t calibration_version = 0;
  std::vector<view_detections_t> views;
  std::vector<person_primitive3d_t> persons;
};

struct tracked_observation_t {
  uint64_t frame_number = 0;
  int64_t timestamp_us = 0;
  int track_id = -1;
  std::vector<std::array<Eigen::Vector3d, k_num_wholebody>> points_133;
  std::vector<std::array<Eigen::Vector2d, k_num_body_joints>> corrected_body_uv;
  std::vector<std::array<double, k_num_body_joints>> corrected_body_score;
  std::array<bool, k_num_body_joints> weak_body_pairs{};
  std::array<Eigen::Vector3d, k_num_body_joints> body_3d_mm;
  std::array<Eigen::Vector3d, k_num_extra_keypoints> extra_3d_mm;
  std::array<bool, k_num_extra_keypoints> extra_valid{};
  hand_primitive3d_t left_hand;
  hand_primitive3d_t right_hand;
  std::vector<double> sync_delta_ms;
  std::vector<bool> dropped_views;

  tracked_observation_t() {
    for (auto& p : body_3d_mm) p = nan_vec3();
    for (auto& p : extra_3d_mm) p = nan_vec3();
    weak_body_pairs.fill(false);
    extra_valid.fill(false);
  }
};

inline std::vector<calibrated_camera_t> decode_calibration_snapshot(
    const stargazer::CalibrationSnapshot& snap) {
  std::vector<calibrated_camera_t> cams;
  cams.reserve(static_cast<size_t>(snap.cameras_size()));
  const Eigen::Matrix3d s_yup_to_ydown = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();

  for (int i = 0; i < snap.cameras_size(); ++i) {
    const auto& c = snap.cameras(i);
    calibrated_camera_t cam;
    cam.name = c.name();
    cam.width = c.width();
    cam.height = c.height();
    cam.pixel_scale = 1080.0 / static_cast<double>(std::max<uint32_t>(1, c.height()));

    cam.K.setIdentity();
    cam.K(0, 0) = c.intrinsics().focal_length().x() * cam.pixel_scale;
    cam.K(1, 1) = c.intrinsics().focal_length().y() * cam.pixel_scale;
    cam.K(0, 2) = c.intrinsics().principal_point().x() * cam.pixel_scale;
    cam.K(1, 2) = c.intrinsics().principal_point().y() * cam.pixel_scale;

    cam.dist = {
        c.intrinsics().distortion().k1(), c.intrinsics().distortion().k2(),
        c.intrinsics().distortion().p1(), c.intrinsics().distortion().p2(),
        c.intrinsics().distortion().k3(),
    };

    Eigen::Matrix3d r_yup = Eigen::Matrix3d::Identity();
    if (c.rotation_row_major_size() == 9) {
      for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
          r_yup(row, col) = c.rotation_row_major(row * 3 + col);
        }
      }
    }
    cam.R = r_yup * s_yup_to_ydown;
    cam.t = Eigen::Vector3d(c.translation().x() * 1000.0, c.translation().y() * 1000.0,
                            c.translation().z() * 1000.0);

    Eigen::Matrix<double, 3, 4> rt;
    rt.leftCols<3>() = cam.R;
    rt.col(3) = cam.t;
    cam.P = cam.K * rt;
    cams.push_back(std::move(cam));
  }
  return cams;
}

inline hand_primitive3d_t decode_hand_primitive(const stargazer::HandPrimitive3D& pb) {
  hand_primitive3d_t h;
  h.observed = pb.observed();
  if (pb.landmarks_xyz_size() == k_num_hand_landmarks * 3) {
    for (int k = 0; k < k_num_hand_landmarks; ++k) {
      const Eigen::Vector3d p_m(pb.landmarks_xyz(3 * k + 0), pb.landmarks_xyz(3 * k + 1),
                                pb.landmarks_xyz(3 * k + 2));
      h.landmarks_mm[k] = yup_m_to_solver_mm(p_m);
    }
  }
  if (pb.flexion_deg_size() == k_num_hand_digits * 2) {
    for (int d = 0; d < k_num_hand_digits; ++d) {
      h.flexion_deg[d] = Eigen::Vector2d(pb.flexion_deg(2 * d + 0), pb.flexion_deg(2 * d + 1));
    }
  }
  if (pb.digit_confidence_size() == k_num_hand_digits) {
    for (int d = 0; d < k_num_hand_digits; ++d) {
      h.digit_confidence[d] = pb.digit_confidence(d);
    }
  }
  if (pb.digit_inferred_size() == k_num_hand_digits) {
    for (int d = 0; d < k_num_hand_digits; ++d) {
      h.digit_inferred[d] = pb.digit_inferred(d);
    }
  }
  if (pb.raw_valid_size() == k_num_hand_landmarks) {
    for (int k = 0; k < k_num_hand_landmarks; ++k) {
      h.raw_valid[k] = pb.raw_valid(k);
    }
  }
  return h;
}

inline pose_primitive_frame_t decode_pose_primitive_frame(
    const stargazer::PosePrimitiveFrame& pb, const std::vector<calibrated_camera_t>& cams) {
  pose_primitive_frame_t out;
  out.frame_number = pb.frame_number();
  out.timestamp_us = pb.timestamp_us();
  out.calibration_version = pb.calibration_version();

  const bool is_133 = (pb.layout() == stargazer::KEYPOINT_LAYOUT_COCO_WHOLEBODY_133);

  out.views.reserve(static_cast<size_t>(pb.views_size()));
  for (int vi = 0; vi < pb.views_size(); ++vi) {
    const auto& v_pb = pb.views(vi);
    view_detections_t v;
    v.camera_index = v_pb.camera_index();
    v.camera_name = v_pb.camera_name();
    v.capture_timestamp_us = v_pb.capture_timestamp_us();
    v.sync_delta_ms = v_pb.sync_delta_ms();
    v.dropped = v_pb.dropped();

    const double scale = (v.camera_index < cams.size()) ? cams[v.camera_index].pixel_scale : 1.0;

    v.detections.reserve(static_cast<size_t>(v_pb.detections_size()));
    for (int di = 0; di < v_pb.detections_size(); ++di) {
      const auto& d_pb = v_pb.detections(di);
      detection2d_t det;
      det.bbox = {
          d_pb.bbox().left() * scale,
          d_pb.bbox().top() * scale,
          d_pb.bbox().right() * scale,
          d_pb.bbox().bottom() * scale,
      };
      det.bbox_score = d_pb.bbox().score();
      det.undistorted = d_pb.undistorted();
      det.flip_tta_body = d_pb.flip_tta_body();

      const int num_kps = d_pb.keypoints_uvs_size() / 3;
      if (is_133 && num_kps == k_num_wholebody) {
        for (int k = 0; k < k_num_wholebody; ++k) {
          det.keypoints_133[k] =
              Eigen::Vector3d(d_pb.keypoints_uvs(3 * k + 0) * scale,
                              d_pb.keypoints_uvs(3 * k + 1) * scale, d_pb.keypoints_uvs(3 * k + 2));
        }
      } else if (num_kps == k_num_active65) {
        for (int k = 0; k < k_num_active65; ++k) {
          const int wb = k_active65_indices[k];
          det.keypoints_133[wb] =
              Eigen::Vector3d(d_pb.keypoints_uvs(3 * k + 0) * scale,
                              d_pb.keypoints_uvs(3 * k + 1) * scale, d_pb.keypoints_uvs(3 * k + 2));
        }
      }
      v.detections.push_back(std::move(det));
    }
    out.views.push_back(std::move(v));
  }

  out.persons.reserve(static_cast<size_t>(pb.persons_size()));
  for (int pi = 0; pi < pb.persons_size(); ++pi) {
    const auto& p_pb = pb.persons(pi);
    person_primitive3d_t person;
    person.pelvis_center_mm = yup_m_to_solver_mm(Eigen::Vector3d(
        p_pb.pelvis_center().x(), p_pb.pelvis_center().y(), p_pb.pelvis_center().z()));
    person.body_bias_applied = p_pb.body_bias_applied();

    for (int si = 0; si < p_pb.sources_size(); ++si) {
      const auto& s_pb = p_pb.sources(si);
      source_ref_t ref;
      ref.camera_index = s_pb.camera_index();
      ref.detection_index = s_pb.detection_index();
      ref.chain_consistent = s_pb.chain_consistent();
      const double scale =
          (ref.camera_index < cams.size()) ? cams[ref.camera_index].pixel_scale : 1.0;
      if (s_pb.corrected_body_uvs_size() == k_num_body_joints * 3) {
        for (int j = 0; j < k_num_body_joints; ++j) {
          ref.corrected_body_uv[j] = Eigen::Vector2d(s_pb.corrected_body_uvs(3 * j + 0) * scale,
                                                     s_pb.corrected_body_uvs(3 * j + 1) * scale);
          ref.corrected_body_score[j] = s_pb.corrected_body_uvs(3 * j + 2);
        }
      }
      person.sources[ref.camera_index] = std::move(ref);
    }

    const int num_pts = p_pb.keypoints_xyzc_size() / 4;
    const auto& body_idx = is_133 ? k_body_rtm_indices : k_body_active65_indices;
    const auto& extra_idx = is_133 ? k_extra_rtm_indices : k_extra_active65_indices;

    for (int j = 0; j < k_num_body_joints; ++j) {
      const int idx = body_idx[j];
      if (idx < num_pts) {
        const double conf = p_pb.keypoints_xyzc(4 * idx + 3);
        person.body_conf[j] = conf;
        if (conf > 0.0) {
          const Eigen::Vector3d p_m(p_pb.keypoints_xyzc(4 * idx + 0),
                                    p_pb.keypoints_xyzc(4 * idx + 1),
                                    p_pb.keypoints_xyzc(4 * idx + 2));
          if (is_finite_vec3(p_m)) {
            person.body_3d_mm[j] = yup_m_to_solver_mm(p_m);
          }
        }
      }
    }

    for (int e = 0; e < k_num_extra_keypoints; ++e) {
      const int idx = extra_idx[e];
      if (idx < num_pts) {
        const double conf = p_pb.keypoints_xyzc(4 * idx + 3);
        if (conf > 0.0) {
          const Eigen::Vector3d p_m(p_pb.keypoints_xyzc(4 * idx + 0),
                                    p_pb.keypoints_xyzc(4 * idx + 1),
                                    p_pb.keypoints_xyzc(4 * idx + 2));
          if (is_finite_vec3(p_m)) {
            person.extra_3d_mm[e] = yup_m_to_solver_mm(p_m);
            person.extra_valid[e] = true;
          }
        }
      }
    }

    if (p_pb.weak_body_pairs_size() == k_num_body_joints) {
      for (int j = 0; j < k_num_body_joints; ++j) {
        person.weak_body_pairs[j] = p_pb.weak_body_pairs(j);
      }
    }

    person.left_hand = decode_hand_primitive(p_pb.left_hand());
    person.right_hand = decode_hand_primitive(p_pb.right_hand());
    out.persons.push_back(std::move(person));
  }

  return out;
}

}  // namespace marionette::core
