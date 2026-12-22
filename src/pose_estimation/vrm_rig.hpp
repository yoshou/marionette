#pragma once

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <glm/glm.hpp>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace marionette::pose_estimation {

// Generic VRM 0.x humanoid rig resolved dynamically from `extensions.VRM.humanoid.humanBones`.
// Also resolves optional intermediate spine/neck nodes, finger tip nodes, skirt hem nodes,
// hair chains, blink morph target, and foot sole contact vertices.
struct vrm_rig_indices_t {
  int hips = -1;
  std::array<int, 2> upper_leg = {-1, -1};  // [left, right]
  std::array<int, 2> lower_leg = {-1, -1};
  std::array<int, 2> foot = {-1, -1};
  std::array<int, 2> toes = {-1, -1};

  // Ordered chain from spine -> ... -> upperChest (length >= 2; 4 on Alicia: 45,46,47,48).
  std::vector<int> spine_chain;
  // Ordered chain from neck -> ... -> head (length >= 2; 3 on Alicia: 74,75,76).
  std::vector<int> neck_head_chain;

  std::array<int, 2> shoulder = {-1, -1};  // [left, right]
  std::array<int, 2> upper_arm = {-1, -1};
  std::array<int, 2> lower_arm = {-1, -1};
  std::array<int, 2> hand = {-1, -1};

  // [side (0=L, 1=R)][digit (0=Thumb, 1=Index, 2=Middle, 3=Ring, 4=Little)][joint (0=Prox, 1=Int,
  // 2=Dist, 3=Tip or -1)]
  std::array<std::array<std::array<int, 4>, 5>, 2> fingers{};

  // Optional secondary animation chains (empty if absent in a VRM model).
  std::vector<int> skirt_hem;
  std::vector<std::vector<int>> skirt_chains;
  std::vector<std::vector<int>> hair_chains;
  std::vector<std::vector<int>> scarf_chains;
  std::vector<std::vector<int>> frill_chains;

  // Optional blink morph target metadata.
  int blink_mesh = -1;
  int blink_node = -1;
  int blink_target_index = -1;
  int blink_target_count = 0;

  vrm_rig_indices_t() {
    for (auto& side : fingers) {
      for (auto& digit : side) {
        digit.fill(-1);
      }
    }
  }
};

struct vrm_pose_frame_t {
  std::vector<Eigen::Matrix3d> local_rot;  // [num_nodes] local 3x3 rotation
  Eigen::Vector3d root_pos = Eigen::Vector3d::Zero();
  double blink = 0.0;
  std::optional<int64_t> timestamp_us = std::nullopt;  // Untimed clips use fixed fps.
};

class vrm_rig {
 public:
  bool load_from_file(const std::string& vrm_path);
  bool load_from_glb_bytes(const std::vector<uint8_t>& blob);

  bool is_loaded() const { return !node_names_.empty(); }
  size_t num_nodes() const { return node_names_.size(); }

  const vrm_rig_indices_t& idx() const { return idx_; }
  const std::vector<std::string>& node_names() const { return node_names_; }
  const std::vector<int>& parents() const { return parents_; }
  const std::vector<Eigen::Vector3d>& bind() const { return bind_; }
  const std::vector<Eigen::Vector3d>& rest() const { return rest_; }
  const std::array<std::vector<Eigen::Vector3d>, 2>& shoe_vertices() const { return shoe_; }
  const std::map<std::string, int>& humanoid_bone_nodes() const { return humanoid_bones_; }

  // Return bind offset of child of joint `node` (or synthetic tip offset if tip node missing).
  Eigen::Vector3d finger_segment_bind(int side, int digit, int joint) const;

  // Forward kinematics for a single frame.
  void fk(const std::vector<Eigen::Matrix3d>& local_rot, const Eigen::Vector3d& hips_pos,
          std::vector<Eigen::Matrix3d>& out_world_rot,
          std::vector<Eigen::Vector3d>& out_world_pos) const;

  // Convert a solved pose into VRM humanoid bone local glm::mat4 map for model_drawer
  // (conjugated by diag(-1, 1, -1) to match model_drawer's X/Z mesh axis flip).
  std::map<std::string, glm::mat4> to_viewer_bone_transforms(
      const std::vector<Eigen::Matrix3d>& local_rot, const Eigen::Vector3d& hips_pos) const;

  // Convert a solved pose into per-node local glm::mat4 transforms for all glTF nodes
  // (including intermediate spine/neck and secondary skirt/hair nodes).
  std::vector<glm::mat4> to_viewer_node_transforms(const std::vector<Eigen::Matrix3d>& local_rot,
                                                   const Eigen::Vector3d& hips_pos) const;

  // Bake animation into a standard glTF 2.0 .glb matching mocap/rig.py:Alicia.save().
  bool save_glb(const std::string& output_path, const std::string& clip_name,
                const std::vector<vrm_pose_frame_t>& frames, double fps,
                const std::string& recording = "",
                const std::string& dataset = "Marionette_CPP") const;

 private:
  vrm_rig_indices_t idx_;
  std::vector<std::string> node_names_;
  std::vector<int> parents_;
  std::vector<std::vector<int>> children_;
  std::vector<Eigen::Vector3d> bind_;
  std::vector<Eigen::Vector3d> rest_;
  std::array<std::vector<Eigen::Vector3d>, 2> shoe_;
  std::map<std::string, int> humanoid_bones_;
  std::map<int, int> mtoon_shade_tex_;
  std::map<int, double> mtoon_cutoff_;

  // Original raw glTF JSON string + BIN buffer kept for lossless GLB animation baking.
  std::string raw_json_str_;
  std::vector<uint8_t> raw_bin_;
};

}  // namespace marionette::pose_estimation
