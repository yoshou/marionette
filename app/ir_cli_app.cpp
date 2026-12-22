/// @file ir_cli_app.cpp
/// @brief Track IR markers from a Stargazer sphere stream or MK3D file and optionally
///        export timestamped 15-bone poses and VRM animation.

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/quaternion.hpp>
#include <glm/gtx/transform.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

#include "articulation_solver.hpp"
#include "frame.hpp"
#include "ir_marker_stream.hpp"
#include "model.hpp"
#include "model_detector.hpp"
#include "motion_tracker.hpp"
#include "point_cloud.hpp"
#include "pose_computation.hpp"
#include "registration.hpp"
#include "retarget.hpp"
#include "vrm_rig.hpp"

namespace {

using marionette::app::ir_marker_stream;
using marionette::app::marker_frame_t;
using namespace marionette::core;
using namespace marionette::tracking;
using namespace marionette::optimization;
using namespace marionette::pose_estimation;

class null_streambuf : public std::streambuf {
 protected:
  int overflow(int c) override { return c; }
};

struct scoped_cout_silencer {
  std::streambuf* saved = nullptr;
  null_streambuf null_buf;
  explicit scoped_cout_silencer(bool enable) {
    if (enable) {
      saved = std::cout.rdbuf(&null_buf);
    }
  }
  ~scoped_cout_silencer() {
    if (saved) {
      std::cout.rdbuf(saved);
    }
  }
};

static const std::vector<std::string> kTrackedBones = {
    "Spine",       "Chest",       "Neck",        "upper_leg.L", "lower_leg.L",
    "foot.L",      "upper_leg.R", "lower_leg.R", "foot.R",      "upper_arm.L",
    "lower_arm.L", "hand.L",      "upper_arm.R", "lower_arm.R", "hand.R",
};

volatile std::sig_atomic_t stop_requested = 0;

void request_stop(int) { stop_requested = 1; }

struct mk3d_file_t {
  uint32_t num_cameras = 0;
  double fps = 90.0;
  double global_t0_ms = 0.0;
  std::vector<marker_frame_t> frames;
};

template <typename T>
bool read_pod(std::ifstream& ifs, T& val) {
  return static_cast<bool>(ifs.read(reinterpret_cast<char*>(&val), sizeof(T)));
}

template <typename T>
void write_pod(std::ofstream& ofs, const T& val) {
  ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

bool load_mk3d(const std::string& path, mk3d_file_t& out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return false;
  char magic[4] = {};
  if (!ifs.read(magic, 4) || std::string(magic, 4) != "MK3D") return false;
  uint32_t ver = 0, nf = 0;
  if (!read_pod(ifs, ver) || ver != 1) return false;
  if (!read_pod(ifs, nf) || !read_pod(ifs, out.num_cameras) || !read_pod(ifs, out.fps) ||
      !read_pod(ifs, out.global_t0_ms)) {
    return false;
  }
  out.frames.resize(nf);
  for (uint32_t i = 0; i < nf; ++i) {
    auto& f = out.frames[i];
    uint32_t nm = 0;
    if (!read_pod(ifs, f.frame_number) || !read_pod(ifs, f.timestamp_ms) || !read_pod(ifs, nm)) {
      return false;
    }
    f.markers.resize(nm);
    for (uint32_t m = 0; m < nm; ++m) {
      float xyz[3] = {};
      if (!ifs.read(reinterpret_cast<char*>(xyz), sizeof(xyz))) return false;
      f.markers[m] = glm::vec3(xyz[0], xyz[1], xyz[2]);
    }
  }
  return true;
}

struct tracked_record_t {
  uint64_t frame_number = 0;
  double timestamp_ms = 0.0;
  uint8_t valid = 0;
  float median_marker_err = 0.0f;
  float max_art_dist = 0.0f;
  std::array<glm::mat4, 15> bone_poses{};
};

// Evaluate tracking residual using tracked bone global poses against observed markers.
void evaluate_tracking_quality(const model_data& instanced_model,
                               const std::map<std::string, glm::mat4>& poses,
                               const std::vector<glm::vec3>& obs_markers,
                               float& out_median_marker_err, float& out_max_art_dist) {
  out_median_marker_err = 1.0f;
  out_max_art_dist = 1.0f;
  if (obs_markers.empty() || poses.empty()) return;

  // 1. Median nearest-neighbor distance from transformed model markers to observed 3D markers.
  std::vector<float> errs;
  errs.reserve(80);
  for (const auto& bname : kTrackedBones) {
    auto pit = poses.find(bname);
    auto cit = instanced_model.clusters.find(bname);
    if (pit == poses.end() || cit == instanced_model.clusters.end()) continue;
    const glm::mat4 delta = pit->second * cit->second.inv_pose;
    for (const auto& wp : cit->second.points) {
      const glm::vec3 p = glm::vec3(delta * glm::vec4(wp.position, 1.0f));
      float best_d2 = std::numeric_limits<float>::max();
      for (const auto& q : obs_markers) {
        const glm::vec3 d = p - q;
        const float d2 = glm::dot(d, d);
        if (d2 < best_d2) best_d2 = d2;
      }
      errs.push_back(std::sqrt(best_d2));
    }
  }
  if (!errs.empty()) {
    std::sort(errs.begin(), errs.end());
    out_median_marker_err = errs[errs.size() / 2];
  }

  // 2. Max articulation distance between child bone origin in parent frame vs child frame.
  float max_art = 0.0f;
  const auto pairs = get_articulation_pairs();
  for (const auto& [parent_name, child_name] : pairs) {
    auto pp = poses.find(parent_name);
    auto cp = poses.find(child_name);
    auto pc = instanced_model.clusters.find(parent_name);
    auto cc = instanced_model.clusters.find(child_name);
    if (pp == poses.end() || cp == poses.end() || pc == instanced_model.clusters.end() ||
        cc == instanced_model.clusters.end()) {
      continue;
    }
    const glm::vec3 joint_rest = glm::vec3(cc->second.pose[3]);
    const glm::vec3 j_parent =
        glm::vec3(pp->second * pc->second.inv_pose * glm::vec4(joint_rest, 1.0f));
    const glm::vec3 j_child = glm::vec3(cp->second[3]);
    max_art = std::max(max_art, glm::distance(j_parent, j_child));
  }
  out_max_art_dist = max_art;
}

bool write_irtr(const std::string& path, double fps, double global_t0_ms,
                const std::vector<tracked_record_t>& records) {
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path());
  }
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open()) return false;

  const char magic[4] = {'I', 'R', 'T', 'R'};
  ofs.write(magic, 4);
  const uint32_t ver = 1;
  const uint32_t nf = static_cast<uint32_t>(records.size());
  const uint32_t nb = static_cast<uint32_t>(kTrackedBones.size());
  write_pod(ofs, ver);
  write_pod(ofs, nf);
  write_pod(ofs, nb);
  write_pod(ofs, fps);
  write_pod(ofs, global_t0_ms);

  for (const auto& bname : kTrackedBones) {
    const uint32_t len = static_cast<uint32_t>(bname.size());
    write_pod(ofs, len);
    ofs.write(bname.data(), len);
  }

  for (const auto& rec : records) {
    write_pod(ofs, rec.frame_number);
    write_pod(ofs, rec.timestamp_ms);
    write_pod(ofs, rec.valid);
    write_pod(ofs, rec.median_marker_err);
    write_pod(ofs, rec.max_art_dist);
    for (size_t b = 0; b < kTrackedBones.size(); ++b) {
      // Write column-major 16 floats matching glm::mat4 memory layout.
      float mat[16];
      for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
          mat[c * 4 + r] = rec.bone_poses[b][c][r];
        }
      }
      ofs.write(reinterpret_cast<const char*>(mat), sizeof(mat));
    }
  }
  return ofs.good();
}

Eigen::Matrix3d glm_to_eigen_rot_vrm(const glm::mat4& m) {
  // Convert from viewer/TrackingModel space (Y-up, +Z front, +X left) to glTF/VRM 0.x raw space
  // (Y-up, -Z front, -X left) via conjugation by S_xz = diag(-1, 1, -1).
  static const double s[3] = {-1.0, 1.0, -1.0};
  Eigen::Matrix3d R;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      R(r, c) = s[r] * static_cast<double>(m[c][r]) * s[c];
    }
  }
  // Orthonormalize via SVD.
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d Rn = svd.matrixU() * svd.matrixV().transpose();
  if (Rn.determinant() < 0.0) {
    Eigen::Matrix3d U = svd.matrixU();
    U.col(2) *= -1.0;
    Rn = U * svd.matrixV().transpose();
  }
  return Rn;
}

Eigen::Vector3d glm_to_eigen_pos_vrm(const glm::vec3& v) {
  return Eigen::Vector3d(-static_cast<double>(v.x), static_cast<double>(v.y),
                         -static_cast<double>(v.z));
}

vrm_pose_frame_t retarget_frame(const vrm_rig& rig, const retarget_model& tpose_model,
                                const model_data& instanced_model,
                                const std::map<std::string, glm::mat4>& raw_map) {
  static const std::map<std::string, std::string> parents = {
      {"upper_arm.L", "Chest"},
      {"lower_arm.L", "upper_arm.L"},
      {"hand.L", "lower_arm.L"},
      {"upper_arm.R", "Chest"},
      {"lower_arm.R", "upper_arm.R"},
      {"hand.R", "lower_arm.R"},
      {"upper_leg.L", "Spine"},
      {"lower_leg.L", "upper_leg.L"},
      {"foot.L", "lower_leg.L"},
      {"upper_leg.R", "Spine"},
      {"lower_leg.R", "upper_leg.R"},
      {"foot.R", "lower_leg.R"},
      {"Chest", "Spine"},
      {"Neck", "Chest"},
  };
  static const std::map<std::string, std::string> bone_to_vrm = {
      {"Spine", "hips"},
      {"Chest", "chest"},
      {"Neck", "neck"},
      {"upper_arm.L", "leftUpperArm"},
      {"lower_arm.L", "leftLowerArm"},
      {"hand.L", "leftHand"},
      {"upper_arm.R", "rightUpperArm"},
      {"lower_arm.R", "rightLowerArm"},
      {"hand.R", "rightHand"},
      {"upper_leg.L", "leftUpperLeg"},
      {"lower_leg.L", "leftLowerLeg"},
      {"foot.L", "leftFoot"},
      {"upper_leg.R", "rightUpperLeg"},
      {"lower_leg.R", "rightLowerLeg"},
      {"foot.R", "rightFoot"},
  };

  const auto& hb = rig.humanoid_bone_nodes();
  const double vrm_leg_len = (rig.rest()[static_cast<size_t>(rig.idx().upper_leg[0])] -
                              rig.rest()[static_cast<size_t>(rig.idx().foot[0])])
                                 .norm();
  const double src_leg_len =
      glm::distance(glm::vec3(instanced_model.clusters.at("upper_leg.L").pose[3]),
                    glm::vec3(instanced_model.clusters.at("foot.L").pose[3]));
  const double leg_scale = (src_leg_len > 0.1) ? (vrm_leg_len / src_leg_len) : 1.0;

  const auto norm_poses = tpose_model.compute_normalized_pose(raw_map);

  vrm_pose_frame_t vf;
  vf.local_rot.assign(rig.num_nodes(), Eigen::Matrix3d::Identity());
  for (const auto& [src_name, vrm_name] : bone_to_vrm) {
    auto it = hb.find(vrm_name);
    if (it == hb.end() || it->second < 0) continue;
    const glm::mat4 local_m = get_bone_local_transform(src_name, parents, norm_poses);
    vf.local_rot[static_cast<size_t>(it->second)] = glm_to_eigen_rot_vrm(local_m);
  }

  const glm::vec3 spine_pos = glm::vec3(raw_map.at("Spine")[3]);
  vf.root_pos = glm_to_eigen_pos_vrm(spine_pos) * leg_scale;

  // Ground clearance using VRM shoe sole vertices.
  std::vector<Eigen::Matrix3d> wr;
  std::vector<Eigen::Vector3d> wp;
  rig.fk(vf.local_rot, vf.root_pos, wr, wp);
  double min_y = 1e30;
  for (int side = 0; side < 2; ++side) {
    const int fidx = rig.idx().foot[side];
    for (const auto& sv : rig.shoe_vertices()[side]) {
      min_y =
          std::min(min_y, (wp[static_cast<size_t>(fidx)] + wr[static_cast<size_t>(fidx)] * sv).y());
    }
  }
  if (min_y < 1e20) {
    vf.root_pos.y() -= min_y;
  }

  return vf;
}

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " (--markers <markers3d.bin> | --endpoint <host:port>) [options]\n"
      << "Options:\n"
      << "  --markers <path>          Input MK3D 3D markers binary\n"
      << "  --endpoint <host:port>    Subscribe to Stargazer IR markers until EOF or Ctrl+C\n"
      << "  --max-frames <N>          Stop after N valid poses (0 = unlimited)\n"
      << "  --model <path>            TrackingModel.json path\n"
      << "  --default-pose <path>     DefaultPose.json path\n"
      << "  --output-poses <path>     Output IRTR tracked 15-bone poses binary\n"
      << "  --vrm <path>              Target VRM 0.x path for direct GLB output\n"
      << "  --output-glb <path>       Output animated .glb path\n"
      << "  --clip-name <name>        Animation clip name (default: IR_Mocap)\n"
      << "  --recording <name>        Optional recording label stored in GLB metadata\n"
      << "  --dataset <name>          Dataset label stored in GLB metadata (default: "
         "Marionette_IR)\n"
      << "  --start-frame <N>         First MK3D frame index (default: 0)\n"
      << "  --end-frame <N>           Last MK3D frame index inclusive (<0 = all, default: -1)\n"
      << "  --min-detect-markers <N>  Min markers required to attempt detection (default: 40)\n"
      << "  --redetect-err <m>        Reject poses above this median marker error (default: "
         "0.08)\n"
      << "  --verbose                 Print per-frame tracker timing stdout\n";
}

}  // namespace

int main(int argc, char** argv) try {
  std::string markers_path;
  std::string endpoint;
  size_t max_frames = 0;
  std::string model_path = "data/TrackingModel.json";
  std::string default_pose_path = "data/DefaultPose.json";
  std::string output_poses;
  std::string vrm_path;
  std::string output_glb;
  std::string clip_name = "IR_Mocap";
  std::string recording;
  std::string dataset = "Marionette_IR";
  int64_t start_frame = 0;
  int64_t end_frame = -1;
  size_t min_detect_markers = 40;
  float redetect_err = 0.08f;
  bool verbose = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
      return argv[++i];
    };
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--markers") {
      markers_path = next();
    } else if (arg == "--endpoint") {
      endpoint = next();
    } else if (arg == "--max-frames") {
      max_frames = std::stoull(next());
    } else if (arg == "--model") {
      model_path = next();
    } else if (arg == "--default-pose") {
      default_pose_path = next();
    } else if (arg == "--output-poses") {
      output_poses = next();
    } else if (arg == "--vrm") {
      vrm_path = next();
    } else if (arg == "--output-glb") {
      output_glb = next();
    } else if (arg == "--clip-name") {
      clip_name = next();
    } else if (arg == "--recording") {
      recording = next();
    } else if (arg == "--dataset") {
      dataset = next();
    } else if (arg == "--start-frame") {
      start_frame = std::stoll(next());
    } else if (arg == "--end-frame") {
      end_frame = std::stoll(next());
    } else if (arg == "--min-detect-markers") {
      min_detect_markers = static_cast<size_t>(std::stoul(next()));
    } else if (arg == "--redetect-err") {
      redetect_err = std::stof(next());
    } else if (arg == "--verbose") {
      verbose = true;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  if (markers_path.empty() == endpoint.empty() ||
      (!endpoint.empty() && (start_frame != 0 || end_frame != -1)) ||
      (vrm_path.empty() != output_glb.empty()) || !std::isfinite(redetect_err) ||
      redetect_err <= 0 || min_detect_markers == 0) {
    print_usage(argv[0]);
    return 1;
  }

  mk3d_file_t mk3d;
  if (!markers_path.empty()) {
    if (!load_mk3d(markers_path, mk3d)) {
      std::cerr << "[marionette_ir_cli] Failed to load MK3D: " << markers_path << "\n";
      return 1;
    }
    std::cerr << "[marionette_ir_cli] Loaded " << mk3d.frames.size()
              << " frames (fps=" << std::fixed << std::setprecision(3) << mk3d.fps << ") from "
              << markers_path << "\n";
  }

  model_data model;
  model.load(model_path);
  {
    const std::vector<std::tuple<std::string, float, float>> twist_bounds = {
        {"upper_leg.R", -90.f, 90.f}, {"lower_leg.R", -45.f, 45.f}, {"upper_leg.L", 0.f, 0.f},
        {"lower_leg.L", -45.f, 45.f}, {"foot.R", 0.f, 0.f},         {"foot.L", 0.f, 0.f},
        {"upper_arm.R", -90.f, 90.f}, {"lower_arm.R", -90.f, 90.f}, {"upper_arm.L", -90.f, 90.f},
        {"lower_arm.L", -90.f, 90.f}, {"hand.R", 0.f, 0.f},         {"hand.L", 0.f, 0.f},
        {"Chest", 0.f, 0.f},          {"Spine", 0.f, 0.f},          {"Neck", 0.f, 0.f},
    };
    for (const auto& [name, lb, ub] : twist_bounds) {
      auto& cluster = model.clusters.at(name);
      cluster.min_twist_angle = lb;
      cluster.max_twist_angle = ub;
    }
  }

  const size_t i_begin = static_cast<size_t>(
      std::clamp<int64_t>(start_frame, 0, static_cast<int64_t>(mk3d.frames.size())));
  const size_t i_end = (end_frame < 0)
                           ? mk3d.frames.size()
                           : static_cast<size_t>(std::clamp<int64_t>(
                                 end_frame + 1, 0, static_cast<int64_t>(mk3d.frames.size())));

  if (endpoint.empty() && i_begin >= i_end) {
    std::cerr << "[marionette_ir_cli] Empty frame range.\n";
    return 1;
  }

  bool tracking_active = false;
  bool has_instanced_model = false;
  model_data instanced_model = model;
  model_instance_data model_instance;
  std::unique_ptr<motion_tracker> tracker;
  size_t bad_streak = 0;
  size_t redetect_count = 0;
  size_t valid_count = 0;

  std::vector<tracked_record_t> records;
  if (!output_poses.empty()) records.reserve(i_end - i_begin);
  vrm_rig rig;
  retarget_model tpose_model;
  std::vector<vrm_pose_frame_t> glb_frames;
  if (!output_glb.empty()) {
    if (!rig.load_from_file(vrm_path)) {
      std::cerr << "[marionette_ir_cli] Failed to load VRM: " << vrm_path << "\n";
      return 1;
    }
    tpose_model.load(default_pose_path);
  }

  std::unique_ptr<ir_marker_stream> stream;
  if (!endpoint.empty()) {
    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);
    stream = std::make_unique<ir_marker_stream>(endpoint);
    std::cerr << "[marionette_ir_cli] Subscribing to " << endpoint << "\n";
  }

  const auto wall_start = std::chrono::steady_clock::now();
  bool stream_failed = false;
  size_t processed = 0;
  size_t rejected = 0;
  size_t stale_timestamps = 0;
  double last_timestamp_ms = -1;
  {
    scoped_cout_silencer silencer(!verbose);
    while (max_frames == 0 || valid_count < max_frames) {
      marker_frame_t src;
      if (stream) {
        try {
          if (!stream->next(src, !tracking_active, stop_requested)) break;
        } catch (const std::exception& e) {
          std::cerr << "[marionette_ir_cli] " << e.what() << "\n";
          stream_failed = true;
          break;
        }
        if (src.timestamp_ms <= last_timestamp_ms) {
          if (++stale_timestamps == 1)
            std::cerr << "[marionette_ir_cli] Skipping non-increasing capture timestamps.\n";
          continue;
        }
        if (processed == 0) mk3d.global_t0_ms = src.timestamp_ms;
        last_timestamp_ms = src.timestamp_ms;
      } else {
        if (i_begin + processed >= i_end) break;
        src = std::move(mk3d.frames[i_begin + processed]);
      }
      ++processed;
      frame_data_t frame;
      frame.frame_number = src.frame_number;
      frame.markers = std::move(src.markers);

      tracked_record_t rec;
      rec.frame_number = src.frame_number;
      rec.timestamp_ms = src.timestamp_ms;
      rec.valid = 0;
      for (auto& m : rec.bone_poses) m = glm::mat4(1.0f);

      std::map<std::string, glm::mat4> poses;

      if (!tracking_active) {
        if (frame.markers.size() >= min_detect_markers) {
          model_instance_data det =
              has_instanced_model ? detect_model(instanced_model, frame) : model_instance_data();
          if (det.clusters.empty()) {
            det = detect_model(model, frame);
          }
          if (!det.clusters.empty()) {
            if (has_instanced_model) ++redetect_count;
            model_instance = det;
            if (!has_instanced_model) {
              instanced_model = model;
            }
            point_cloud target_cloud(frame.markers);
            target_cloud.build_index();
            for (auto& cluster : model_instance.clusters) {
              cluster.target =
                  find_target_points(cluster.cluster, cluster.fit_result, target_cloud);
            }
            if (!has_instanced_model) {
              for (std::size_t c = 0; c < model_instance.clusters.size(); ++c) {
                const auto sources =
                    find_source_points(model_instance.clusters[c].cluster,
                                       model_instance.clusters[c].fit_result, target_cloud);
                instanced_model.clusters[model_instance.clusters[c].cluster.name].points = sources;
              }
              has_instanced_model = true;
            }
            tracker = std::make_unique<motion_tracker>();
            tracking_active = true;
            bad_streak = 0;
            const auto init_poses = compute_pose(model_instance);
            for (size_t j = 0; j < init_poses.size(); ++j) {
              poses.insert(std::make_pair(model_instance.clusters[j].cluster.name, init_poses[j]));
            }
            std::cerr << "[marionette_ir_cli] Detected subject at frame " << src.frame_number
                      << " (t=" << std::fixed << std::setprecision(2)
                      << (src.timestamp_ms - mk3d.global_t0_ms) * 1e-3
                      << "s, markers=" << frame.markers.size() << ")\n";
          }
        }
      } else {
        if (frame.markers.size() < 10) {
          tracking_active = false;
          bad_streak = 0;
        } else {
          tracker->track_frame(instanced_model, frame, model_instance);
          const auto intra = compute_pose(tracker->keyframe_clusters, tracker->params);
          for (size_t j = 0; j < intra.size(); ++j) {
            poses.insert(
                std::make_pair(tracker->keyframe_clusters.clusters[j].cluster.name, intra[j]));
          }
        }
      }

      if (tracking_active && poses.size() >= kTrackedBones.size()) {
        float med_err = 0.0f, max_art = 0.0f;
        evaluate_tracking_quality(instanced_model, poses, frame.markers, med_err, max_art);
        rec.median_marker_err = med_err;
        rec.max_art_dist = max_art;

        bool acceptable =
            std::isfinite(med_err) && med_err <= redetect_err && std::isfinite(max_art);
        for (const auto& name : kTrackedBones) {
          const auto& pose = poses.at(name);
          for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) acceptable &= std::isfinite(pose[c][r]);
          }
        }
        if (acceptable && !output_glb.empty()) {
          auto vf = retarget_frame(rig, tpose_model, instanced_model, poses);
          acceptable =
              vf.root_pos.allFinite() && std::all_of(vf.local_rot.begin(), vf.local_rot.end(),
                                                     [](const auto& r) { return r.allFinite(); });
          if (acceptable) {
            vf.timestamp_us = std::llround(src.timestamp_ms * 1000.0);
            glb_frames.push_back(std::move(vf));
          }
        }
        if (acceptable) {
          bad_streak = 0;
          rec.valid = 1;
          for (size_t b = 0; b < kTrackedBones.size(); ++b)
            rec.bone_poses[b] = poses.at(kTrackedBones[b]);
          ++valid_count;
        } else {
          // Keep short occlusions in the time line but never bake a bad pose.
          ++rejected;
          if (++bad_streak >= 10) tracking_active = false;
        }
      }
      if (!output_poses.empty()) records.push_back(rec);
      if (processed % 500 == 0) {
        const double el =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        std::cerr << "[marionette_ir_cli] Processed " << processed
                  << " frames (valid=" << valid_count << ", rejected=" << rejected << ", "
                  << std::fixed << std::setprecision(1) << processed / std::max(1e-6, el)
                  << " fps)\n";
      }
    }
  }
  const auto skipped = stream ? stream->skipped() : 0;
  stream.reset();
  std::cerr << "[marionette_ir_cli] Done: processed=" << processed << " valid=" << valid_count
            << " rejected=" << rejected << " redetect=" << redetect_count << " skipped=" << skipped
            << " stale_timestamps=" << stale_timestamps << "\n";

  if (!output_poses.empty()) {
    if (!write_irtr(output_poses, mk3d.fps, mk3d.global_t0_ms, records)) {
      std::cerr << "[marionette_ir_cli] Failed to write IRTR: " << output_poses << "\n";
      return 1;
    }
    std::cerr << "[marionette_ir_cli] Wrote " << output_poses << " (" << records.size()
              << " frames, " << valid_count << " valid)\n";
  }

  if (!output_glb.empty()) {
    if (glb_frames.empty()) {
      std::cerr << "[marionette_ir_cli] No valid poses for GLB export.\n";
      return 1;
    }
    const std::filesystem::path p(output_glb);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    if (!rig.save_glb(output_glb, clip_name, glb_frames, mk3d.fps, recording, dataset)) {
      std::cerr << "[marionette_ir_cli] Failed to save GLB: " << output_glb << "\n";
      return 1;
    }
    std::cerr << "[marionette_ir_cli] Wrote GLB: " << output_glb << " (" << glb_frames.size()
              << " frames)\n";
  }

  if (stream_failed || processed == 0) return 1;
  return 0;
} catch (const std::exception& e) {
  std::cerr << "[marionette_ir_cli] " << e.what() << "\n";
  return 1;
}
