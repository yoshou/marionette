#include "pose_primitive_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>

namespace marionette::tracking {

using namespace marionette::core;

std::vector<std::pair<int, int>> hungarian_assign(const Eigen::MatrixXd& cost) {
  const int orig_rows = static_cast<int>(cost.rows());
  const int orig_cols = static_cast<int>(cost.cols());
  if (orig_rows == 0 || orig_cols == 0) {
    return {};
  }

  const bool transposed = (orig_rows > orig_cols);
  const int n = transposed ? orig_cols : orig_rows;
  const int m = transposed ? orig_rows : orig_cols;

  auto get_cost = [&](int i, int j) -> double {
    return transposed ? cost(j - 1, i - 1) : cost(i - 1, j - 1);
  };

  std::vector<double> u(static_cast<size_t>(n + 1), 0.0);
  std::vector<double> v(static_cast<size_t>(m + 1), 0.0);
  std::vector<int> p(static_cast<size_t>(m + 1), 0);
  std::vector<int> way(static_cast<size_t>(m + 1), 0);

  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(static_cast<size_t>(m + 1), std::numeric_limits<double>::infinity());
    std::vector<bool> used(static_cast<size_t>(m + 1), false);
    do {
      used[j0] = true;
      const int i0 = p[j0];
      double delta = std::numeric_limits<double>::infinity();
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (!used[j]) {
          const double cur = get_cost(i0, j) - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);

    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  std::vector<std::pair<int, int>> result;
  result.reserve(static_cast<size_t>(n));
  for (int j = 1; j <= m; ++j) {
    if (p[j] > 0) {
      if (transposed) {
        result.emplace_back(j - 1, p[j] - 1);
      } else {
        result.emplace_back(p[j] - 1, j - 1);
      }
    }
  }
  std::sort(result.begin(), result.end());
  return result;
}

std::vector<int> compute_actor_overlap_counts(
    const calibrated_camera_t& cam,
    const std::vector<std::array<Eigen::Vector3d, k_num_body_joints>>& bodies_mm) {
  const size_t num_actors = bodies_mm.size();
  std::vector<int> counts(num_actors, 0);
  if (num_actors <= 1) {
    return counts;
  }

  const double fx = cam.K(0, 0);
  std::vector<std::array<Eigen::Vector2d, k_num_body_joints>> uv(num_actors);
  std::vector<std::array<double, k_num_body_joints>> z(num_actors);
  for (size_t a = 0; a < num_actors; ++a) {
    for (int j = 0; j < k_num_body_joints; ++j) {
      uv[a][j] = cam.project(bodies_mm[a][j]);
      z[a][j] = cam.depth(bodies_mm[a][j]);
    }
  }

  std::vector<std::array<bool, k_num_body_joints>> mask(num_actors);
  for (auto& m : mask) m.fill(false);

  auto apply_capsule = [&](size_t other, const Eigen::Vector2d& u, const Eigen::Vector2d& axis,
                           double z0, double z1, double radius_mm) {
    const double denom = std::max(axis.squaredNorm(), 1.0);
    for (size_t a = 0; a < num_actors; ++a) {
      if (a == other) continue;
      for (int j = 0; j < k_num_body_joints; ++j) {
        const Eigen::Vector2d diff = uv[a][j] - u;
        const double t = std::clamp(diff.dot(axis) / denom, 0.0, 1.0);
        const double dz = z0 + t * (z1 - z0);
        const double dist_mm = (diff - axis * t).norm() * dz / fx;
        if (dist_mm < radius_mm && (z[a][j] - dz) > 180.0) {
          mask[a][j] = true;
        }
      }
    }
  };

  for (size_t other = 0; other < num_actors; ++other) {
    for (int b = 0; b < 8; ++b) {
      const int ia = k_body_bones[b].first;
      const int ib = k_body_bones[b].second;
      const double radius = (b < 4) ? 75.0 : 88.0;
      apply_capsule(other, uv[other][ia], uv[other][ib] - uv[other][ia], z[other][ia], z[other][ib],
                    radius);
    }
    const Eigen::Vector3d pelvis = 0.5 * (bodies_mm[other][3] + bodies_mm[other][9]);
    const Eigen::Vector3d shoulders = 0.5 * (bodies_mm[other][0] + bodies_mm[other][6]);
    const Eigen::Vector3d head = shoulders + 0.36 * (shoulders - pelvis);
    const Eigen::Vector2d uv_p = cam.project(pelvis);
    const Eigen::Vector2d uv_s = cam.project(shoulders);
    const Eigen::Vector2d uv_h = cam.project(head);
    apply_capsule(other, uv_p, uv_s - uv_p, cam.depth(pelvis), cam.depth(shoulders), 190.0);
    apply_capsule(other, uv_h, Eigen::Vector2d::Zero(), cam.depth(head), cam.depth(head), 120.0);
  }

  for (size_t a = 0; a < num_actors; ++a) {
    int c = 0;
    for (int j = 0; j < k_num_body_joints; ++j) {
      if (mask[a][j]) ++c;
    }
    counts[a] = c;
  }
  return counts;
}

pose_primitive_tracker::pose_primitive_tracker(std::vector<calibrated_camera_t> cameras,
                                               int max_gap, std::string primary_camera_name)
    : cameras_(std::move(cameras)), max_gap_(max_gap) {
  primary_cam_idx_ = 0;
  if (!primary_camera_name.empty()) {
    for (size_t i = 0; i < cameras_.size(); ++i) {
      if (cameras_[i].name == primary_camera_name) {
        primary_cam_idx_ = static_cast<int>(i);
        break;
      }
    }
  }
}

void pose_primitive_tracker::reset() {
  next_id_ = 0;
  primary_track_id_ = -1;
  frame_idx_ = 0;
  tracks_.clear();
}

int pose_primitive_tracker::select_primary_candidate(
    const std::vector<person_primitive3d_t>& persons) const {
  if (persons.empty()) {
    return -1;
  }

  const size_t n = persons.size();
  std::vector<int> valid_counts(n, 0);
  bool any_complete = false;
  for (size_t i = 0; i < n; ++i) {
    int vc = 0;
    for (int j = 0; j < k_num_body_joints; ++j) {
      if (is_finite_vec3(persons[i].body_3d_mm[j])) ++vc;
    }
    valid_counts[i] = vc;
    if (vc >= 9) any_complete = true;
  }

  if (!any_complete) {
    return static_cast<int>(std::distance(
        valid_counts.begin(), std::max_element(valid_counts.begin(), valid_counts.end())));
  }

  std::vector<int> hidden(n, 0);
  if (n > 1 && !cameras_.empty()) {
    std::vector<std::array<Eigen::Vector3d, k_num_body_joints>> filled(n);
    for (size_t i = 0; i < n; ++i) {
      for (int j = 0; j < k_num_body_joints; ++j) {
        filled[i][j] = is_finite_vec3(persons[i].body_3d_mm[j]) ? persons[i].body_3d_mm[j]
                                                                : persons[i].pelvis_center_mm;
      }
    }
    hidden = compute_actor_overlap_counts(cameras_[primary_cam_idx_], filled);
  }

  int best_idx = -1;
  double best_cost = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (valid_counts[i] < 9) continue;
    const double horiz =
        std::hypot(persons[i].pelvis_center_mm.x(), persons[i].pelvis_center_mm.z());
    const double cost = horiz - 3000.0 * static_cast<double>(hidden[i]);
    if (cost < best_cost) {
      best_cost = cost;
      best_idx = static_cast<int>(i);
    }
  }
  return best_idx;
}

tracked_observation_t pose_primitive_tracker::pack_observation(
    const pose_primitive_frame_t& frame, const person_track_state_t& track,
    const person_primitive3d_t* person) const {
  const size_t n_views = cameras_.size();
  tracked_observation_t obs;
  obs.frame_number = frame.frame_number;
  obs.timestamp_us = frame.timestamp_us;
  obs.track_id = track.track_id;

  obs.points_133.resize(n_views);
  obs.corrected_body_uv.resize(n_views);
  obs.corrected_body_score.resize(n_views);
  obs.sync_delta_ms.assign(n_views, nan_d());
  obs.dropped_views.assign(n_views, true);

  for (size_t v = 0; v < n_views; ++v) {
    for (auto& kp : obs.points_133[v]) kp = Eigen::Vector3d(nan_d(), nan_d(), nan_d());
    for (auto& uv : obs.corrected_body_uv[v]) uv = nan_vec2();
    obs.corrected_body_score[v].fill(0.0);
  }

  std::map<uint32_t, const view_detections_t*> view_by_idx;
  for (const auto& v : frame.views) {
    view_by_idx[v.camera_index] = &v;
  }

  for (size_t v_idx = 0; v_idx < n_views; ++v_idx) {
    auto it = view_by_idx.find(static_cast<uint32_t>(v_idx));
    if (it != view_by_idx.end() && !it->second->dropped) {
      obs.dropped_views[v_idx] = false;
      obs.sync_delta_ms[v_idx] = static_cast<double>(it->second->sync_delta_ms);
    }
  }

  std::set<uint32_t> used_views;
  if (person != nullptr) {
    for (const auto& [cam_idx, ref] : person->sources) {
      if (cam_idx >= n_views) continue;
      auto vit = view_by_idx.find(cam_idx);
      if (vit != view_by_idx.end() && ref.detection_index < vit->second->detections.size()) {
        obs.points_133[cam_idx] = vit->second->detections[ref.detection_index].keypoints_133;
      }
      obs.corrected_body_uv[cam_idx] = ref.corrected_body_uv;
      obs.corrected_body_score[cam_idx] = ref.corrected_body_score;
      used_views.insert(cam_idx);
    }
  }

  // 2D fallback re-association for missed views using tracked pelvis projection.
  const Eigen::Vector3d ref_pelvis =
      (person != nullptr) ? person->pelvis_center_mm : track.pelvis_mm;
  for (uint32_t cam_idx = 0; cam_idx < n_views; ++cam_idx) {
    if (used_views.count(cam_idx) || obs.dropped_views[cam_idx]) continue;
    auto vit = view_by_idx.find(cam_idx);
    if (vit == view_by_idx.end() || vit->second->detections.empty()) continue;

    const auto& cam = cameras_[cam_idx];
    const double depth = cam.depth(ref_pelvis);
    if (depth <= 100.0) continue;
    const Eigen::Vector2d expected = cam.project(ref_pelvis);

    double best_dist = 220.0;
    const detection2d_t* best_det = nullptr;
    for (const auto& det : vit->second->detections) {
      const auto& lh = det.keypoints_133[11];
      const auto& rh = det.keypoints_133[12];
      if (!std::isfinite(lh.x()) || !std::isfinite(lh.y()) || !std::isfinite(rh.x()) ||
          !std::isfinite(rh.y())) {
        continue;
      }
      if (0.5 * (lh.z() + rh.z()) <= 0.12) continue;
      const Eigen::Vector2d mid(0.5 * (lh.x() + rh.x()), 0.5 * (lh.y() + rh.y()));
      const double dist_mm = (mid - expected).norm() * depth / cam.K(0, 0);
      if (dist_mm < best_dist) {
        best_dist = dist_mm;
        best_det = &det;
      }
    }
    if (best_det != nullptr) {
      obs.points_133[cam_idx] = best_det->keypoints_133;
      for (int j = 0; j < k_num_body_joints; ++j) {
        const auto& kp = best_det->keypoints_133[k_body_rtm_indices[j]];
        obs.corrected_body_uv[cam_idx][j] = Eigen::Vector2d(kp.x(), kp.y());
        obs.corrected_body_score[cam_idx][j] = kp.z();
      }
    }
  }

  if (person != nullptr) {
    obs.weak_body_pairs = person->weak_body_pairs;
    obs.body_3d_mm = person->body_3d_mm;
    obs.extra_3d_mm = person->extra_3d_mm;
    obs.extra_valid = person->extra_valid;
    obs.left_hand = person->left_hand;
    obs.right_hand = person->right_hand;
  }
  return obs;
}

std::optional<tracked_observation_t> pose_primitive_tracker::update(
    const pose_primitive_frame_t& frame) {
  const int t = frame_idx_++;
  const auto& persons = frame.persons;

  std::vector<size_t> active_indices;
  for (size_t i = 0; i < tracks_.size(); ++i) {
    if ((t - tracks_[i].last_frame_idx) <= max_gap_) {
      active_indices.push_back(i);
    }
  }

  std::map<int, const person_primitive3d_t*> matched_person_for_track;
  std::set<size_t> unmatched_persons;
  for (size_t i = 0; i < persons.size(); ++i) {
    unmatched_persons.insert(i);
  }

  if (!active_indices.empty() && !persons.empty()) {
    const int n_act = static_cast<int>(active_indices.size());
    const int n_per = static_cast<int>(persons.size());
    Eigen::MatrixXd dist(n_act, n_per);
    Eigen::MatrixXd cost(n_act, n_per);
    std::vector<double> gate(static_cast<size_t>(n_act));

    for (int r = 0; r < n_act; ++r) {
      const auto& tr = tracks_[active_indices[r]];
      gate[r] = 220.0 + 25.0 * static_cast<double>(t - tr.last_frame_idx);
      for (int c = 0; c < n_per; ++c) {
        const double d = (tr.pelvis_mm - persons[c].pelvis_center_mm).norm();
        dist(r, c) = d;
        cost(r, c) = (d < gate[r]) ? d : 1e6;
      }
    }

    for (const auto& [r, c] : hungarian_assign(cost)) {
      if (dist(r, c) < gate[r]) {
        auto& tr = tracks_[active_indices[r]];
        const auto& p = persons[c];
        tr.last_frame_idx = t;
        tr.pelvis_mm = p.pelvis_center_mm;
        for (int j = 0; j < k_num_body_joints; ++j) {
          if (is_finite_vec3(p.body_3d_mm[j])) {
            tr.last_body_mm[j] = p.body_3d_mm[j];
          }
        }
        tr.hits += 1;
        matched_person_for_track[tr.track_id] = &p;
        unmatched_persons.erase(static_cast<size_t>(c));
      }
    }
  }

  std::map<size_t, int> spawned_track_id;
  for (size_t idx : unmatched_persons) {
    person_track_state_t tr;
    tr.track_id = next_id_++;
    tr.last_frame_idx = t;
    tr.pelvis_mm = persons[idx].pelvis_center_mm;
    tr.last_body_mm = persons[idx].body_3d_mm;
    tr.hits = 1;
    tracks_.push_back(tr);
    matched_person_for_track[tr.track_id] = &persons[idx];
    spawned_track_id[idx] = tr.track_id;
  }

  if (primary_track_id_ < 0) {
    const int chosen = select_primary_candidate(persons);
    if (chosen < 0) {
      return std::nullopt;
    }
    auto sit = spawned_track_id.find(static_cast<size_t>(chosen));
    if (sit != spawned_track_id.end()) {
      primary_track_id_ = sit->second;
    } else {
      for (const auto& [tid, ptr] : matched_person_for_track) {
        if (ptr == &persons[static_cast<size_t>(chosen)]) {
          primary_track_id_ = tid;
          break;
        }
      }
    }
  }

  person_track_state_t* primary = nullptr;
  for (auto& tr : tracks_) {
    if (tr.track_id == primary_track_id_) {
      primary = &tr;
      break;
    }
  }
  if (primary == nullptr) {
    return std::nullopt;
  }

  const person_primitive3d_t* matched = nullptr;
  auto mit = matched_person_for_track.find(primary->track_id);
  if (mit != matched_person_for_track.end()) {
    matched = mit->second;
  }

  if (matched == nullptr && (t - primary->last_frame_idx) > max_gap_ && !persons.empty()) {
    double best_d = 500.0;
    const person_primitive3d_t* best_p = nullptr;
    for (const auto& p : persons) {
      const double d = (p.pelvis_center_mm - primary->pelvis_mm).norm();
      if (d < best_d) {
        best_d = d;
        best_p = &p;
      }
    }
    if (best_p != nullptr) {
      matched = best_p;
      primary->last_frame_idx = t;
      primary->pelvis_mm = best_p->pelvis_center_mm;
    }
  }

  return pack_observation(frame, *primary, matched);
}

}  // namespace marionette::tracking
