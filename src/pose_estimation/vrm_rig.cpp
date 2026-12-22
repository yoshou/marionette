#include "vrm_rig.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace marionette::pose_estimation {

namespace {

uint32_t read_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void write_u32_le(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xff));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xff));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xff));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xff));
}

void append_chunk(std::vector<uint8_t>& out, const char tag[4], const uint8_t* data, size_t len,
                  uint8_t pad_byte) {
  const size_t pad = (4 - (len % 4)) % 4;
  write_u32_le(out, static_cast<uint32_t>(len + pad));
  out.insert(out.end(), tag, tag + 4);
  out.insert(out.end(), data, data + len);
  out.insert(out.end(), pad, pad_byte);
}

std::vector<Eigen::Vector3d> read_vec3_accessor(const nlohmann::json& doc,
                                                const std::vector<uint8_t>& bin, int acc_idx) {
  const auto& acc = doc["accessors"][acc_idx];
  const auto& bv = doc["bufferViews"][acc["bufferView"].get<int>()];
  const size_t count = acc["count"].get<size_t>();
  const size_t offset = bv.value("byteOffset", size_t{0}) + acc.value("byteOffset", size_t{0});
  const size_t stride = bv.value("byteStride", size_t{12});
  std::vector<Eigen::Vector3d> pts;
  pts.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const size_t off = offset + i * stride;
    if (off + 12 > bin.size()) break;
    float v[3];
    std::memcpy(v, bin.data() + off, 12);
    pts.emplace_back(static_cast<double>(v[0]), static_cast<double>(v[1]),
                     static_cast<double>(v[2]));
  }
  return pts;
}

bool starts_with(const std::string& s, const std::string& prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return s;
}

std::vector<int> trace_chain_inclusive(int ancestor, int descendant,
                                       const std::vector<int>& parents) {
  std::vector<int> rev;
  int cur = descendant;
  while (cur >= 0) {
    rev.push_back(cur);
    if (cur == ancestor) break;
    cur = parents[static_cast<size_t>(cur)];
  }
  if (rev.empty() || rev.back() != ancestor) {
    return {ancestor, descendant};
  }
  std::reverse(rev.begin(), rev.end());
  return rev;
}

}  // namespace

bool vrm_rig::load_from_file(const std::string& vrm_path) {
  std::ifstream ifs(vrm_path, std::ios::binary);
  if (!ifs.is_open()) {
    return false;
  }
  std::vector<uint8_t> blob((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
  return load_from_glb_bytes(blob);
}

bool vrm_rig::load_from_glb_bytes(const std::vector<uint8_t>& blob) {
  if (blob.size() < 28) return false;
  if (std::memcmp(blob.data(), "glTF", 4) != 0) return false;
  const uint32_t version = read_u32_le(blob.data() + 4);
  if (version != 2) return false;
  const uint32_t json_len = read_u32_le(blob.data() + 12);
  if (std::memcmp(blob.data() + 16, "JSON", 4) != 0) return false;
  if (20 + json_len + 8 > blob.size()) return false;

  raw_json_str_.assign(reinterpret_cast<const char*>(blob.data() + 20), json_len);
  const auto doc = nlohmann::json::parse(raw_json_str_);

  const size_t bin_header_off = 20 + json_len;
  const uint32_t bin_chunk_len = read_u32_le(blob.data() + bin_header_off);
  const size_t bin_data_off = bin_header_off + 8;
  const size_t buf_byte_len = doc["buffers"][0]["byteLength"].get<size_t>();
  const size_t copy_len =
      std::min({buf_byte_len, static_cast<size_t>(bin_chunk_len), blob.size() - bin_data_off});
  raw_bin_.assign(blob.begin() + bin_data_off, blob.begin() + bin_data_off + copy_len);

  const auto& nodes = doc["nodes"];
  const size_t n_nodes = nodes.size();
  node_names_.resize(n_nodes);
  parents_.assign(n_nodes, -1);
  children_.assign(n_nodes, {});
  bind_.assign(n_nodes, Eigen::Vector3d::Zero());
  rest_.assign(n_nodes, Eigen::Vector3d::Zero());

  for (size_t i = 0; i < n_nodes; ++i) {
    node_names_[i] = nodes[i].value("name", "");
    if (nodes[i].contains("translation")) {
      const auto& t = nodes[i]["translation"];
      bind_[i] = Eigen::Vector3d(t[0].get<double>(), t[1].get<double>(), t[2].get<double>());
    }
    if (nodes[i].contains("children")) {
      for (const auto& c : nodes[i]["children"]) {
        const int ci = c.get<int>();
        children_[i].push_back(ci);
        if (ci >= 0 && static_cast<size_t>(ci) < n_nodes) {
          parents_[static_cast<size_t>(ci)] = static_cast<int>(i);
        }
      }
    }
  }

  // Compute global rest positions (topological order: visit parent before child).
  std::vector<bool> visited(n_nodes, false);
  auto compute_rest = [&](auto&& self, size_t i) -> void {
    if (visited[i]) return;
    if (parents_[i] >= 0) {
      self(self, static_cast<size_t>(parents_[i]));
      rest_[i] = rest_[static_cast<size_t>(parents_[i])] + bind_[i];
    } else {
      rest_[i] = bind_[i];
    }
    visited[i] = true;
  };
  for (size_t i = 0; i < n_nodes; ++i) {
    compute_rest(compute_rest, i);
  }

  // Resolve standard VRM 0.x humanoid bone mapping.
  humanoid_bones_.clear();
  idx_ = vrm_rig_indices_t{};
  if (doc.contains("extensions") && doc["extensions"].contains("VRM") &&
      doc["extensions"]["VRM"].contains("humanoid") &&
      doc["extensions"]["VRM"]["humanoid"].contains("humanBones")) {
    for (const auto& hb : doc["extensions"]["VRM"]["humanoid"]["humanBones"]) {
      const std::string bname = hb["bone"].get<std::string>();
      const int nid = hb["node"].get<int>();
      humanoid_bones_[bname] = nid;
    }
  }

  auto get_bone = [&](const std::string& name) -> int {
    auto it = humanoid_bones_.find(name);
    return (it != humanoid_bones_.end()) ? it->second : -1;
  };

  idx_.hips = get_bone("hips");
  idx_.upper_leg = {get_bone("leftUpperLeg"), get_bone("rightUpperLeg")};
  idx_.lower_leg = {get_bone("leftLowerLeg"), get_bone("rightLowerLeg")};
  idx_.foot = {get_bone("leftFoot"), get_bone("rightFoot")};
  idx_.toes = {get_bone("leftToes"), get_bone("rightToes")};
  idx_.shoulder = {get_bone("leftShoulder"), get_bone("rightShoulder")};
  idx_.upper_arm = {get_bone("leftUpperArm"), get_bone("rightUpperArm")};
  idx_.lower_arm = {get_bone("leftLowerArm"), get_bone("rightLowerArm")};
  idx_.hand = {get_bone("leftHand"), get_bone("rightHand")};

  const int spine = get_bone("spine");
  const int chest = get_bone("chest");
  const int upper_chest = get_bone("upperChest");
  const int top_chest = (upper_chest >= 0) ? upper_chest : chest;
  if (spine >= 0 && top_chest >= 0) {
    idx_.spine_chain = trace_chain_inclusive(spine, top_chest, parents_);
  }

  const int neck = get_bone("neck");
  const int head = get_bone("head");
  if (neck >= 0 && head >= 0) {
    idx_.neck_head_chain = trace_chain_inclusive(neck, head, parents_);
  }

  // Resolve all 30 finger bones + optional distal tip child nodes.
  constexpr std::array<const char*, 2> side_prefix = {"left", "right"};
  constexpr std::array<const char*, 5> digit_names = {"Thumb", "Index", "Middle", "Ring", "Little"};
  constexpr std::array<const char*, 3> joint_suffix = {"Proximal", "Intermediate", "Distal"};
  for (int s = 0; s < 2; ++s) {
    for (int d = 0; d < 5; ++d) {
      for (int j = 0; j < 3; ++j) {
        const std::string key = std::string(side_prefix[s]) + digit_names[d] + joint_suffix[j];
        idx_.fingers[s][d][j] = get_bone(key);
      }
      const int dist = idx_.fingers[s][d][2];
      if (dist >= 0 && !children_[static_cast<size_t>(dist)].empty()) {
        idx_.fingers[s][d][3] = children_[static_cast<size_t>(dist)][0];
      }
    }
  }

  if (idx_.hips < 0 || idx_.foot[0] < 0 || idx_.foot[1] < 0 || idx_.spine_chain.empty() ||
      idx_.neck_head_chain.empty()) {
    return false;
  }

  // Optional secondary skirt hem children of hips.
  idx_.skirt_hem.clear();
  for (int c : children_[static_cast<size_t>(idx_.hips)]) {
    const std::string& cname = node_names_[static_cast<size_t>(c)];
    if (starts_with(cname, "skirt")) {
      idx_.skirt_hem.push_back(c);
    }
  }
  std::sort(idx_.skirt_hem.begin(), idx_.skirt_hem.end());

  // Optional secondary hair chains under head.
  idx_.hair_chains.clear();
  for (int c : children_[static_cast<size_t>(head)]) {
    const std::string& cname = node_names_[static_cast<size_t>(c)];
    if (starts_with(cname, "hair1_") || starts_with(cname, "mituami1")) {
      std::vector<int> chain;
      int cur = c;
      while (cur >= 0) {
        chain.push_back(cur);
        if (children_[static_cast<size_t>(cur)].empty()) break;
        cur = children_[static_cast<size_t>(cur)][0];
      }
      if (!chain.empty()) {
        idx_.hair_chains.push_back(std::move(chain));
      }
    }
  }

  // Generic secondary animation chains from VRM secondaryAnimation.boneGroups.
  idx_.skirt_chains.clear();
  idx_.scarf_chains.clear();
  idx_.frill_chains.clear();
  if (doc.contains("extensions") && doc["extensions"].contains("VRM") &&
      doc["extensions"]["VRM"].contains("secondaryAnimation") &&
      doc["extensions"]["VRM"]["secondaryAnimation"].contains("boneGroups")) {
    const bool need_skirt = idx_.skirt_hem.empty();
    const bool need_hair = idx_.hair_chains.empty();
    for (const auto& bg : doc["extensions"]["VRM"]["secondaryAnimation"]["boneGroups"]) {
      if (!bg.contains("bones") || !bg["bones"].is_array()) continue;
      std::vector<std::vector<int>> chains;
      const std::string comment_low = to_lower(bg.value("comment", ""));
      bool is_skirt = comment_low.find("skirt") != std::string::npos;
      bool is_hair = comment_low.find("hair") != std::string::npos;
      bool is_scarf = comment_low.find("scarf") != std::string::npos;
      bool is_frill = comment_low.find("frill") != std::string::npos;

      for (const auto& root_val : bg["bones"]) {
        if (!root_val.is_number_integer()) continue;
        const int root_b = root_val.get<int>();
        if (root_b < 0 || static_cast<size_t>(root_b) >= n_nodes) continue;
        const std::string rname = to_lower(node_names_[static_cast<size_t>(root_b)]);
        if (starts_with(rname, "sk_") || rname.find("skirt") != std::string::npos) {
          is_skirt = true;
        }
        if (rname.find("hair") != std::string::npos || rname.find("mituami") != std::string::npos) {
          is_hair = true;
        }
        if (rname.find("scarf") != std::string::npos || rname.find("ribbon") != std::string::npos) {
          is_scarf = true;
        }
        if (starts_with(rname, "fri_") || rname.find("frill") != std::string::npos) {
          is_frill = true;
        }

        std::vector<int> chain;
        int cur = root_b;
        while (cur >= 0 && static_cast<size_t>(cur) < n_nodes) {
          chain.push_back(cur);
          if (children_[static_cast<size_t>(cur)].empty()) break;
          cur = children_[static_cast<size_t>(cur)][0];
        }
        if (chain.size() >= 2 &&
            ends_with(to_lower(node_names_[static_cast<size_t>(chain.back())]), "_end")) {
          chain.pop_back();
        }
        if (!chain.empty()) {
          chains.push_back(std::move(chain));
        }
      }

      if (is_skirt && need_skirt) {
        idx_.skirt_chains.insert(idx_.skirt_chains.end(), chains.begin(), chains.end());
      } else if (is_hair && need_hair) {
        idx_.hair_chains.insert(idx_.hair_chains.end(), chains.begin(), chains.end());
      } else if (is_scarf) {
        idx_.scarf_chains.insert(idx_.scarf_chains.end(), chains.begin(), chains.end());
      } else if (is_frill) {
        idx_.frill_chains.insert(idx_.frill_chains.end(), chains.begin(), chains.end());
      }
    }
  }

  // Resolve blink blendshape group (presetName == "blink").
  if (doc.contains("extensions") && doc["extensions"].contains("VRM") &&
      doc["extensions"]["VRM"].contains("blendShapeMaster")) {
    const auto& groups = doc["extensions"]["VRM"]["blendShapeMaster"]["blendShapeGroups"];
    for (const auto& g : groups) {
      if (g.value("presetName", "") == "blink" && g.contains("binds") && !g["binds"].empty()) {
        const int mesh_idx = g["binds"][0]["mesh"].get<int>();
        idx_.blink_mesh = mesh_idx;
        idx_.blink_target_index = g["binds"][0]["index"].get<int>();
        if (mesh_idx >= 0 && static_cast<size_t>(mesh_idx) < doc["meshes"].size()) {
          const auto& prim0 = doc["meshes"][mesh_idx]["primitives"][0];
          if (prim0.contains("targets")) {
            idx_.blink_target_count = static_cast<int>(prim0["targets"].size());
          }
        }
        for (size_t ni = 0; ni < n_nodes; ++ni) {
          if (nodes[ni].contains("mesh") && nodes[ni]["mesh"].get<int>() == mesh_idx) {
            idx_.blink_node = static_cast<int>(ni);
            break;
          }
        }
        break;
      }
    }
  }

  // Resolve MToon shade textures and cutout alpha rules for faithful glTF export.
  mtoon_shade_tex_.clear();
  mtoon_cutoff_.clear();
  if (doc.contains("extensions") && doc["extensions"].contains("VRM") &&
      doc["extensions"]["VRM"].contains("materialProperties")) {
    const auto& mprops = doc["extensions"]["VRM"]["materialProperties"];
    for (size_t mi = 0; mi < mprops.size(); ++mi) {
      const auto& mp = mprops[mi];
      if (mp.contains("textureProperties") && mp["textureProperties"].is_object() &&
          mp["textureProperties"].contains("_ShadeTexture") &&
          mp["textureProperties"]["_ShadeTexture"].is_number_integer()) {
        mtoon_shade_tex_[static_cast<int>(mi)] =
            mp["textureProperties"]["_ShadeTexture"].get<int>();
      }
      if (mp.contains("floatProperties") && mp["floatProperties"].is_object()) {
        const auto& fp = mp["floatProperties"];
        if (fp.value("_BlendMode", 0.0) == 1.0) {
          mtoon_cutoff_[static_cast<int>(mi)] = fp.value("_Cutoff", 0.5);
        }
      }
    }
  }

  // Extract shoe sole contact vertices in foot-local coordinates.
  // Prefer `body_under` mesh (matches AliciaSolid.vrm exactly), otherwise scan all meshes.
  shoe_[0].clear();
  shoe_[1].clear();
  std::vector<Eigen::Vector3d> cand_verts;
  if (doc.contains("meshes")) {
    int preferred_mesh = -1;
    for (size_t mi = 0; mi < doc["meshes"].size(); ++mi) {
      const std::string mname = doc["meshes"][mi].value("name", "");
      if (mname.find("body_under") != std::string::npos) {
        preferred_mesh = static_cast<int>(mi);
        break;
      }
    }
    if (preferred_mesh >= 0) {
      const auto& prim0 = doc["meshes"][preferred_mesh]["primitives"][0];
      if (prim0.contains("attributes") && prim0["attributes"].contains("POSITION")) {
        cand_verts = read_vec3_accessor(doc, raw_bin_, prim0["attributes"]["POSITION"].get<int>());
      }
    } else {
      for (const auto& m : doc["meshes"]) {
        for (const auto& prim : m["primitives"]) {
          if (prim.contains("attributes") && prim["attributes"].contains("POSITION")) {
            auto v = read_vec3_accessor(doc, raw_bin_, prim["attributes"]["POSITION"].get<int>());
            cand_verts.insert(cand_verts.end(), v.begin(), v.end());
          }
        }
      }
    }
  }

  for (int side = 0; side < 2; ++side) {
    const double sign = (side == 0) ? -1.0 : 1.0;
    const Eigen::Vector3d foot_rest = rest_[static_cast<size_t>(idx_.foot[side])];
    for (const auto& p : cand_verts) {
      if (p.x() * sign > 0.0 && p.y() < 0.035) {
        shoe_[side].push_back(p - foot_rest);
      }
    }
    // Generic fallback sole proxy if a VRM has no vertices below 3.5 cm.
    if (shoe_[side].empty()) {
      const double sole_y = -foot_rest.y();
      shoe_[side] = {
          Eigen::Vector3d(-0.04, sole_y, -0.14),
          Eigen::Vector3d(0.04, sole_y, -0.14),
          Eigen::Vector3d(-0.04, sole_y, 0.05),
          Eigen::Vector3d(0.04, sole_y, 0.05),
      };
    }
  }

  return true;
}

Eigen::Vector3d vrm_rig::finger_segment_bind(int side, int digit, int joint) const {
  // Returns bind vector of child node of fingers[side][digit][joint] (i.e. joint + 1).
  if (joint + 1 < 4 && idx_.fingers[side][digit][joint + 1] >= 0) {
    return bind_[static_cast<size_t>(idx_.fingers[side][digit][joint + 1])];
  }
  if (idx_.fingers[side][digit][joint] >= 0) {
    return 0.7 * bind_[static_cast<size_t>(idx_.fingers[side][digit][joint])];
  }
  return Eigen::Vector3d((side == 0) ? -0.02 : 0.02, 0.0, 0.0);
}

void vrm_rig::fk(const std::vector<Eigen::Matrix3d>& local_rot, const Eigen::Vector3d& hips_pos,
                 std::vector<Eigen::Matrix3d>& out_world_rot,
                 std::vector<Eigen::Vector3d>& out_world_pos) const {
  const size_t n = bind_.size();
  out_world_rot = local_rot;
  out_world_pos = bind_;
  out_world_pos[static_cast<size_t>(idx_.hips)] = hips_pos;

  std::vector<bool> done(n, false);
  auto visit = [&](auto&& self, size_t k) -> void {
    if (done[k]) return;
    const int p = parents_[k];
    if (p >= 0) {
      self(self, static_cast<size_t>(p));
      out_world_pos[k] = out_world_pos[static_cast<size_t>(p)] +
                         out_world_rot[static_cast<size_t>(p)] * out_world_pos[k];
      out_world_rot[k] = out_world_rot[static_cast<size_t>(p)] * local_rot[k];
    }
    done[k] = true;
  };
  for (size_t k = 0; k < n; ++k) {
    visit(visit, k);
  }
}

namespace {

// Conjugation by S_xz = diag(-1, 1, -1) matches model_drawer's vertex flip_axis(true, false, true).
glm::mat4 to_viewer_local_mat4(const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
  static const Eigen::Vector3d s(-1.0, 1.0, -1.0);
  glm::mat4 m(1.0f);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      m[c][r] = static_cast<float>(s(r) * R(r, c) * s(c));
    }
    m[3][r] = static_cast<float>(s(r) * t(r));
  }
  return m;
}

}  // namespace

std::map<std::string, glm::mat4> vrm_rig::to_viewer_bone_transforms(
    const std::vector<Eigen::Matrix3d>& local_rot, const Eigen::Vector3d& hips_pos) const {
  std::map<std::string, glm::mat4> out;
  for (const auto& [bname, nid] : humanoid_bones_) {
    if (nid < 0 || static_cast<size_t>(nid) >= local_rot.size()) continue;
    const Eigen::Matrix3d& R = local_rot[static_cast<size_t>(nid)];
    const Eigen::Vector3d t = (nid == idx_.hips) ? hips_pos : bind_[static_cast<size_t>(nid)];
    out[bname] = to_viewer_local_mat4(R, t);
  }
  return out;
}

std::vector<glm::mat4> vrm_rig::to_viewer_node_transforms(
    const std::vector<Eigen::Matrix3d>& local_rot, const Eigen::Vector3d& hips_pos) const {
  const size_t n = std::min(node_names_.size(), local_rot.size());
  std::vector<glm::mat4> out(n, glm::mat4(1.0f));
  for (size_t nid = 0; nid < n; ++nid) {
    const Eigen::Vector3d t = (static_cast<int>(nid) == idx_.hips) ? hips_pos : bind_[nid];
    out[nid] = to_viewer_local_mat4(local_rot[nid], t);
  }
  return out;
}

bool vrm_rig::save_glb(const std::string& output_path, const std::string& clip_name,
                       const std::vector<vrm_pose_frame_t>& frames, double fps,
                       const std::string& recording, const std::string& dataset) const {
  if (!is_loaded() || frames.empty() || !std::isfinite(fps) || fps <= 0.0) {
    return false;
  }

  nlohmann::json doc = nlohmann::json::parse(raw_json_str_);
  std::vector<uint8_t> raw = raw_bin_;

  auto add_accessor = [&](const std::vector<float>& vals, int cols,
                          const std::string& type_str) -> int {
    const size_t pad = (4 - (raw.size() % 4)) % 4;
    raw.insert(raw.end(), pad, 0);
    const size_t byte_offset = raw.size();
    const size_t byte_len = vals.size() * sizeof(float);
    raw.resize(byte_offset + byte_len);
    std::memcpy(raw.data() + byte_offset, vals.data(), byte_len);

    const size_t count = vals.size() / static_cast<size_t>(cols);
    std::vector<double> vmin(static_cast<size_t>(cols), 1e30);
    std::vector<double> vmax(static_cast<size_t>(cols), -1e30);
    for (size_t i = 0; i < count; ++i) {
      for (int c = 0; c < cols; ++c) {
        const double v = static_cast<double>(vals[i * static_cast<size_t>(cols) + c]);
        vmin[static_cast<size_t>(c)] = std::min(vmin[static_cast<size_t>(c)], v);
        vmax[static_cast<size_t>(c)] = std::max(vmax[static_cast<size_t>(c)], v);
      }
    }

    auto& views = doc["bufferViews"];
    auto& accs = doc["accessors"];
    const int bv_idx = static_cast<int>(views.size());
    views.push_back({{"buffer", 0}, {"byteLength", byte_len}, {"byteOffset", byte_offset}});
    const int acc_idx = static_cast<int>(accs.size());
    accs.push_back({
        {"bufferView", bv_idx},
        {"componentType", 5126},
        {"count", count},
        {"type", type_str},
        {"min", vmin},
        {"max", vmax},
    });
    return acc_idx;
  };

  const size_t T = frames.size();
  // Accumulate differences in double precision before converting to glTF seconds.
  // A missing pose must not shorten the clip. Untimed and repeated stamps use the nominal rate.
  std::vector<float> times(T, 0.0f);
  double elapsed = 0.0;
  for (size_t t = 1; t < T; ++t) {
    const auto& prev = frames[t - 1].timestamp_us;
    const auto& curr = frames[t].timestamp_us;
    elapsed += (prev && curr && *curr > *prev)
                   ? (static_cast<double>(*curr) - static_cast<double>(*prev)) * 1e-6
                   : 1.0 / fps;
    times[t] = static_cast<float>(elapsed);
    if (times[t] <= times[t - 1]) times[t] = std::nextafter(times[t - 1], INFINITY);
  }
  const int time_acc = add_accessor(times, 1, "SCALAR");

  nlohmann::json channels = nlohmann::json::array();
  nlohmann::json samplers = nlohmann::json::array();

  auto add_channel = [&](int node_idx, const std::string& path_str, const std::vector<float>& vals,
                         int cols, const std::string& type_str) {
    const int sampler_idx = static_cast<int>(samplers.size());
    channels.push_back(
        {{"sampler", sampler_idx}, {"target", {{"node", node_idx}, {"path", path_str}}}});
    samplers.push_back({
        {"input", time_acc},
        {"interpolation", "LINEAR"},
        {"output", add_accessor(vals, cols, type_str)},
    });
  };

  // Root translation channel.
  std::vector<float> hips_trans(T * 3);
  for (size_t t = 0; t < T; ++t) {
    hips_trans[3 * t + 0] = static_cast<float>(frames[t].root_pos.x());
    hips_trans[3 * t + 1] = static_cast<float>(frames[t].root_pos.y());
    hips_trans[3 * t + 2] = static_cast<float>(frames[t].root_pos.z());
  }
  add_channel(idx_.hips, "translation", hips_trans, 3, "VEC3");

  // Node rotation channels (skip nodes that remain identity on every frame).
  const size_t n_nodes = node_names_.size();
  for (size_t k = 0; k < n_nodes; ++k) {
    bool is_identity = true;
    for (size_t t = 0; t < T; ++t) {
      if ((frames[t].local_rot[k] - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-6) {
        is_identity = false;
        break;
      }
    }
    if (is_identity) continue;

    std::vector<float> quats(T * 4);
    Eigen::Vector4d prev_q(0.0, 0.0, 0.0, 1.0);
    for (size_t t = 0; t < T; ++t) {
      Eigen::Quaterniond q(frames[t].local_rot[k]);
      q.normalize();
      Eigen::Vector4d qv(q.x(), q.y(), q.z(), q.w());
      if (t > 0 && qv.dot(prev_q) < 0.0) {
        qv = -qv;
      }
      prev_q = qv;
      quats[4 * t + 0] = static_cast<float>(qv(0));
      quats[4 * t + 1] = static_cast<float>(qv(1));
      quats[4 * t + 2] = static_cast<float>(qv(2));
      quats[4 * t + 3] = static_cast<float>(qv(3));
    }
    add_channel(static_cast<int>(k), "rotation", quats, 4, "VEC4");
  }

  // Blink morph target weights channel.
  if (idx_.blink_node >= 0 && idx_.blink_target_index >= 0 && idx_.blink_target_count > 0) {
    bool any_blink = false;
    for (size_t t = 0; t < T; ++t) {
      if (frames[t].blink > 0.0) {
        any_blink = true;
        break;
      }
    }
    if (any_blink) {
      std::vector<float> weights(T * static_cast<size_t>(idx_.blink_target_count), 0.0f);
      for (size_t t = 0; t < T; ++t) {
        weights[t * static_cast<size_t>(idx_.blink_target_count) +
                static_cast<size_t>(idx_.blink_target_index)] = static_cast<float>(frames[t].blink);
      }
      add_channel(idx_.blink_node, "weights", weights, 1, "SCALAR");
    }
  }

  if (!doc.contains("animations")) {
    doc["animations"] = nlohmann::json::array();
  }
  doc["animations"].push_back(
      {{"name", clip_name}, {"channels", channels}, {"samplers", samplers}});

  std::string avatar_credit;
  if (!doc["asset"].contains("extras") || !doc["asset"]["extras"].is_object()) {
    doc["asset"]["extras"] = nlohmann::json::object();
  }
  auto& extras = doc["asset"]["extras"];
  // Strip VRM extension into asset.extras.sourceVRM to emit standard glTF 2.0.
  if (doc.contains("extensions") && doc["extensions"].contains("VRM")) {
    if (doc["extensions"]["VRM"].contains("meta")) {
      const auto& meta = doc["extensions"]["VRM"]["meta"];
      const std::string title = meta.value("title", "");
      const std::string author = meta.value("author", "");
      if (!title.empty()) {
        avatar_credit = author.empty() ? title : (title + " © " + author);
      } else if (!author.empty()) {
        avatar_credit = author;
      }
      extras["sourceVRM"] = meta;
    }
    doc["extensions"].erase("VRM");
    if (doc["extensions"].empty()) {
      doc.erase("extensions");
    }
  }
  if (!humanoid_bones_.empty()) {
    nlohmann::json hb_json = nlohmann::json::object();
    for (const auto& [bname, nid] : humanoid_bones_) {
      hb_json[bname] = nid;
    }
    extras["humanoidBones"] = std::move(hb_json);
  }
  if (idx_.blink_mesh >= 0 && idx_.blink_node >= 0 && idx_.blink_target_index >= 0 &&
      idx_.blink_target_count > 0) {
    extras["blinkMeta"] = {
        {"mesh", idx_.blink_mesh},
        {"node", idx_.blink_node},
        {"target", idx_.blink_target_index},
        {"count", idx_.blink_target_count},
    };
  }
  if (!mtoon_shade_tex_.empty() || !mtoon_cutoff_.empty()) {
    nlohmann::json shade_json = nlohmann::json::object();
    for (const auto& [mi, tid] : mtoon_shade_tex_) {
      shade_json[std::to_string(mi)] = tid;
    }
    nlohmann::json cutoff_json = nlohmann::json::object();
    for (const auto& [mi, cut] : mtoon_cutoff_) {
      cutoff_json[std::to_string(mi)] = cut;
    }
    extras["mtoonMeta"] = {
        {"shadeTex", std::move(shade_json)},
        {"cutoff", std::move(cutoff_json)},
    };
  }
  if (doc.contains("extensionsUsed") && doc["extensionsUsed"].is_array()) {
    auto& eu = doc["extensionsUsed"];
    for (auto it = eu.begin(); it != eu.end();) {
      if (it->is_string() && it->get<std::string>() == "VRM") {
        it = eu.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (doc.contains("materials")) {
    for (size_t mi = 0; mi < doc["materials"].size(); ++mi) {
      auto& mat = doc["materials"][mi];
      auto cit = mtoon_cutoff_.find(static_cast<int>(mi));
      if (cit != mtoon_cutoff_.end()) {
        mat["alphaMode"] = "MASK";
        mat["alphaCutoff"] = cit->second;
      } else if (mat.value("alphaMode", "") != "MASK" && mat.contains("alphaCutoff")) {
        mat.erase("alphaCutoff");
      }
    }
  }
  if (doc.contains("scenes") && !doc["scenes"].empty() && doc["nodes"][0].contains("children")) {
    for (const auto& c : doc["nodes"][0]["children"]) {
      doc["scenes"][0]["nodes"].push_back(c);
    }
    doc["nodes"][0].erase("children");
  }

  doc["buffers"][0]["byteLength"] = raw.size();
  const std::string source_label = dataset + (recording.empty() ? "" : (" " + recording));
  doc["asset"]["copyright"] =
      avatar_credit.empty() ? source_label : (avatar_credit + " / " + source_label);

  const std::string json_out = doc.dump();
  std::vector<uint8_t> chunks;
  append_chunk(chunks, "JSON", reinterpret_cast<const uint8_t*>(json_out.data()), json_out.size(),
               ' ');
  append_chunk(chunks, "BIN\0", raw.data(), raw.size(), 0);

  std::vector<uint8_t> glb;
  glb.reserve(12 + chunks.size());
  const char magic[4] = {'g', 'l', 'T', 'F'};
  glb.insert(glb.end(), magic, magic + 4);
  write_u32_le(glb, 2);
  write_u32_le(glb, static_cast<uint32_t>(12 + chunks.size()));
  glb.insert(glb.end(), chunks.begin(), chunks.end());

  std::ofstream ofs(output_path, std::ios::binary);
  if (!ofs.is_open()) return false;
  ofs.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
  return ofs.good();
}

}  // namespace marionette::pose_estimation
