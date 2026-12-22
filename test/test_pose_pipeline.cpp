#include <grpcpp/server_builder.h>
#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <vector>

#include "../app/ir_marker_stream.hpp"
#include "banded_pose_ba.hpp"
#include "humanoid_retargeter.hpp"
#include "motion_tracker.hpp"
#include "pose_computation.hpp"
#include "pose_primitive.hpp"
#include "pose_primitive_tracker.hpp"
#include "vrm_rig.hpp"

using namespace marionette::core;
using namespace marionette::optimization;
using namespace marionette::tracking;
using namespace marionette::pose_estimation;

namespace {

std::vector<calibrated_camera_t> make_synthetic_ring_cameras(int num_cams = 5) {
  std::vector<calibrated_camera_t> cams;
  const double radius = 3200.0;  // mm
  const Eigen::Vector3d target(0.0, -900.0, 0.0);
  const Eigen::Vector3d down(0.0, 1.0, 0.0);  // solver Y-down

  for (int i = 0; i < num_cams; ++i) {
    const double ang = 2.0 * M_PI * static_cast<double>(i) / static_cast<double>(num_cams);
    const Eigen::Vector3d pos(radius * std::cos(ang), -1500.0, radius * std::sin(ang));
    const Eigen::Vector3d z_axis = (target - pos).normalized();
    const Eigen::Vector3d x_axis = down.cross(z_axis).normalized();
    const Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();

    calibrated_camera_t cam;
    cam.name = "cam" + std::to_string(i);
    cam.width = 1920;
    cam.height = 1080;
    cam.pixel_scale = 1.0;
    cam.K << 1100.0, 0.0, 960.0, 0.0, 1100.0, 540.0, 0.0, 0.0, 1.0;
    cam.R.row(0) = x_axis.transpose();
    cam.R.row(1) = y_axis.transpose();
    cam.R.row(2) = z_axis.transpose();
    cam.t = -cam.R * pos;
    Eigen::Matrix<double, 3, 4> rt;
    rt.leftCols<3>() = cam.R;
    rt.col(3) = cam.t;
    cam.P = cam.K * rt;
    cams.push_back(cam);
  }
  return cams;
}

// Standing human 12 body joints in solver Y-down mm (floor at y = 0).
std::array<Eigen::Vector3d, k_num_body_joints> make_standing_body_mm(double t_sec,
                                                                     double x_offset = 0.0) {
  const double sway = 25.0 * std::sin(2.0 * M_PI * 0.5 * t_sec);
  const double arm_swing = 60.0 * std::sin(2.0 * M_PI * 0.7 * t_sec);
  std::array<Eigen::Vector3d, k_num_body_joints> p;
  // 0:LSh, 1:LElb, 2:LWri, 3:LHip, 4:LKne, 5:LAnk
  // 6:RSh, 7:RElb, 8:RWri, 9:RHip, 10:RKne, 11:RAnk
  p[0] = Eigen::Vector3d(x_offset + sway + 170.0, -1420.0, 0.0);
  p[1] = Eigen::Vector3d(x_offset + sway + 240.0, -1140.0, arm_swing);
  p[2] = Eigen::Vector3d(x_offset + sway + 270.0, -880.0, 1.4 * arm_swing);
  p[3] = Eigen::Vector3d(x_offset + sway + 95.0, -940.0, 0.0);
  p[4] = Eigen::Vector3d(x_offset + 95.0, -500.0, 20.0);
  p[5] = Eigen::Vector3d(x_offset + 95.0, -85.0, 0.0);

  p[6] = Eigen::Vector3d(x_offset + sway - 170.0, -1420.0, 0.0);
  p[7] = Eigen::Vector3d(x_offset + sway - 240.0, -1140.0, -arm_swing);
  p[8] = Eigen::Vector3d(x_offset + sway - 270.0, -880.0, -1.4 * arm_swing);
  p[9] = Eigen::Vector3d(x_offset + sway - 95.0, -940.0, 0.0);
  p[10] = Eigen::Vector3d(x_offset - 95.0, -500.0, 20.0);
  p[11] = Eigen::Vector3d(x_offset - 95.0, -85.0, 0.0);
  return p;
}

}  // namespace

TEST(PosePipelineTest, BandedCholeskyMatchesDenseLDLT) {
  const int n = 48;
  const int bw = 12;
  std::mt19937 rng(42);
  std::normal_distribution<double> dist(0.0, 1.0);

  Eigen::MatrixXd L_rand = Eigen::MatrixXd::Zero(n, n);
  for (int i = 0; i < n; ++i) {
    L_rand(i, i) = 3.0 + std::abs(dist(rng));
    for (int j = std::max(0, i - bw / 2); j < i; ++j) {
      L_rand(i, j) = 0.25 * dist(rng);
    }
  }
  const Eigen::MatrixXd A = L_rand * L_rand.transpose();
  Eigen::VectorXd b(n);
  for (int i = 0; i < n; ++i) b(i) = dist(rng);

  Eigen::MatrixXd band = Eigen::MatrixXd::Zero(bw + 1, n);
  for (int j = 0; j < n; ++j) {
    const int i_max = std::min(n - 1, j + bw);
    for (int i = j; i <= i_max; ++i) {
      band(i - j, j) = A(i, j);
    }
  }

  Eigen::VectorXd x_banded = b;
  ASSERT_TRUE(solve_spd_banded_lower(band, x_banded));
  const Eigen::VectorXd x_dense = A.ldlt().solve(b);

  EXPECT_LT((x_banded - x_dense).cwiseAbs().maxCoeff(), 1e-10);
}

TEST(PosePipelineTest, BandedPoseBAOutlierRejection) {
  const auto cams = make_synthetic_ring_cameras(5);
  const int T = 16;

  std::vector<std::array<Eigen::Vector3d, k_num_body_joints>> gt(T);
  std::vector<std::array<Eigen::Vector3d, k_num_body_joints>> seed(T);
  std::vector<std::vector<std::array<Eigen::Vector2d, k_num_body_joints>>> xy(T);
  std::vector<std::vector<std::array<double, k_num_body_joints>>> score(T);
  std::vector<std::array<bool, k_num_body_joints>> weak(T);

  std::mt19937 rng(7);
  std::normal_distribution<double> seed_noise(0.0, 8.0);

  for (int t = 0; t < T; ++t) {
    gt[t] = make_standing_body_mm(static_cast<double>(t) / k_fps);
    weak[t].fill(false);
    xy[t].resize(cams.size());
    score[t].resize(cams.size());

    for (int j = 0; j < k_num_body_joints; ++j) {
      seed[t][j] = gt[t][j] + Eigen::Vector3d(seed_noise(rng), seed_noise(rng), seed_noise(rng));
    }
    for (size_t v = 0; v < cams.size(); ++v) {
      for (int j = 0; j < k_num_body_joints; ++j) {
        xy[t][v][j] = cams[v].project(gt[t][j]);
        score[t][v][j] = 0.9;
      }
    }
  }

  // Inject a large 120 px outlier in camera 0 on the final frame's left wrist.
  xy[T - 1][0][2] += Eigen::Vector2d(120.0, -80.0);

  const auto solved = fit_body_banded(cams, xy, score, seed);
  double max_err_mm = 0.0;
  for (int j = 0; j < k_num_body_joints; ++j) {
    max_err_mm = std::max(max_err_mm, (solved[T - 1][j] - gt[T - 1][j]).norm());
  }
  EXPECT_LT(max_err_mm, 5.0);
}

TEST(PosePipelineTest, PosePrimitiveTrackerMultiPersonAnd2DFallback) {
  const auto cams = make_synthetic_ring_cameras(5);
  pose_primitive_tracker tracker(cams, 10, "cam0");

  auto make_person = [&](double x_off) {
    person_primitive3d_t p;
    p.body_3d_mm = make_standing_body_mm(0.0, x_off);
    p.pelvis_center_mm = 0.5 * (p.body_3d_mm[3] + p.body_3d_mm[9]);
    for (size_t v = 0; v < cams.size(); ++v) {
      source_ref_t ref;
      ref.camera_index = static_cast<uint32_t>(v);
      ref.detection_index = 0;
      for (int j = 0; j < k_num_body_joints; ++j) {
        ref.corrected_body_uv[j] = cams[v].project(p.body_3d_mm[j]);
        ref.corrected_body_score[j] = 0.9;
      }
      p.sources[static_cast<uint32_t>(v)] = ref;
    }
    return p;
  };

  auto fill_views = [&](pose_primitive_frame_t& frame,
                        const std::vector<person_primitive3d_t>& people) {
    frame.views.resize(cams.size());
    for (size_t v = 0; v < cams.size(); ++v) {
      frame.views[v].camera_index = static_cast<uint32_t>(v);
      frame.views[v].camera_name = cams[v].name;
      for (size_t pi = 0; pi < people.size(); ++pi) {
        detection2d_t det;
        det.bbox_score = 0.95;
        for (int j = 0; j < k_num_body_joints; ++j) {
          const Eigen::Vector2d uv = cams[v].project(people[pi].body_3d_mm[j]);
          det.keypoints_133[static_cast<size_t>(k_body_rtm_indices[j])] =
              Eigen::Vector3d(uv.x(), uv.y(), 0.9);
        }
        frame.views[v].detections.push_back(det);
      }
    }
  };

  // Frame 0: two persons along cam0 optical axis; p_far (x=-600) is occluded by p_near (x=+600)
  // in cam0, so primary selection (cost = horiz - 3000 * hidden) selects p_far (track 1).
  pose_primitive_frame_t f0;
  f0.frame_number = 0;
  auto p_near = make_person(600.0);
  auto p_far = make_person(-600.0);
  for (auto& [ci, ref] : p_far.sources) ref.detection_index = 1;
  f0.persons = {p_near, p_far};
  fill_views(f0, f0.persons);

  EXPECT_FALSE(tracker.update(f0));
  EXPECT_FALSE(tracker.update(f0));
  const auto obs0 = tracker.update(f0);
  ASSERT_TRUE(obs0.has_value());
  const int primary_id = obs0->track_id;
  EXPECT_EQ(primary_id, 1);
  EXPECT_LT((obs0->body_3d_mm[3] - p_far.body_3d_mm[3]).norm(), 1e-6);

  // Frame 1: swap person order in protobuf list; tracker must maintain same identity (p_far1).
  pose_primitive_frame_t f1;
  f1.frame_number = 1;
  auto p_near1 = make_person(620.0);
  auto p_far1 = make_person(-580.0);
  for (auto& [ci, ref] : p_near1.sources) ref.detection_index = 1;
  for (auto& [ci, ref] : p_far1.sources) ref.detection_index = 0;
  f1.persons = {p_far1, p_near1};
  fill_views(f1, f1.persons);

  const auto obs1 = tracker.update(f1);
  ASSERT_TRUE(obs1.has_value());
  EXPECT_EQ(obs1->track_id, primary_id);
  EXPECT_LT((obs1->body_3d_mm[3] - p_far1.body_3d_mm[3]).norm(), 1e-6);

  // Frame 2: 3D persons list empty, only 2D detections present -> 2D fallback should re-associate.
  pose_primitive_frame_t f2;
  f2.frame_number = 2;
  fill_views(f2, {p_far1, p_near1});
  const auto obs2 = tracker.update(f2);
  ASSERT_TRUE(obs2.has_value());
  EXPECT_EQ(obs2->track_id, primary_id);
  EXPECT_TRUE(std::isfinite(obs2->points_133[0][k_body_rtm_indices[3]].x()));
}

TEST(PosePipelineTest, TrackerWaitsForConsistentJointsAndReacquiresAfterLoss) {
  const auto cams = make_synthetic_ring_cameras(5);
  pose_primitive_tracker tracker(cams, 10);
  pose_primitive_frame_t frame;
  auto person = [](double x) {
    person_primitive3d_t p;
    p.body_3d_mm = make_standing_body_mm(0.0, x);
    p.pelvis_center_mm = 0.5 * (p.body_3d_mm[3] + p.body_3d_mm[9]);
    for (int i = 0; i < 3; ++i) p.sources[i].camera_index = i;
    return p;
  };
  auto update = [&](std::vector<person_primitive3d_t> people) {
    ++frame.frame_number;
    frame.persons = std::move(people);
    return tracker.update(frame);
  };

  const auto actor = person(0.0);
  auto partial = actor;
  partial.body_3d_mm[0] = partial.body_3d_mm[6] = nan_vec3();
  for (int i = 0; i < 5; ++i) EXPECT_FALSE(update({partial}));
  auto weak = actor;
  weak.sources.erase(2);
  for (int i = 0; i < 5; ++i) EXPECT_FALSE(update({weak}));
  EXPECT_FALSE(update({actor}));
  EXPECT_FALSE(update({actor}));
  EXPECT_FALSE(update({}));
  EXPECT_FALSE(update({actor}));
  EXPECT_FALSE(update({actor}));
  const auto first = update({actor});
  ASSERT_TRUE(first);

  // The other person was present while tracking the performer. Never adopt that track.
  const auto other = person(750.0);
  ASSERT_TRUE(update({actor, other}));
  auto empty = actor;
  empty.body_3d_mm.fill(nan_vec3());
  for (int i = 0; i < 10; ++i) {
    auto held = update({empty, other});
    ASSERT_TRUE(held);
    EXPECT_EQ(held->track_id, first->track_id);
    EXPECT_FALSE(held->body_3d_mm[0].allFinite());
  }
  for (int i = 0; i < 12; ++i) EXPECT_FALSE(update({empty, other}));

  // Two equally plausible new tracks, then one unambiguous return beyond the old 500 mm gate.
  const auto returning = person(-650.0);
  for (int i = 0; i < 4; ++i) EXPECT_FALSE(update({other, returning, actor}));
  const auto recovered = update({other, returning});
  ASSERT_TRUE(recovered);
  EXPECT_NE(recovered->track_id, first->track_id);
  EXPECT_TRUE(recovered->body_3d_mm[3].isApprox(returning.body_3d_mm[3]));
  EXPECT_EQ(tracker.primary_track_id(), recovered->track_id);
}

TEST(PosePipelineTest, GroundProtectorAnchorsAndClampsFloorDip) {
  ground_protector gp;
  const auto clean = make_standing_body_mm(0.0);

  // Establish stationary ground anchor across a multi-frame window (foot.y = -85 mm, speed = 0).
  std::vector<std::array<Eigen::Vector3d, k_num_body_joints>> init_win = {clean, clean, clean};
  gp.apply(init_win, 0, 3);

  // Inject a sudden floor dip + shin collapse on the left leg in the next frame.
  auto dipped = clean;
  dipped[5].y() = -30.0;  // Below -75 mm floor threshold in Y-down coordinates
  dipped[4].y() = -350.0;
  std::vector<std::array<Eigen::Vector3d, k_num_body_joints>> win = {clean, clean, dipped};
  gp.apply(win, 2, 3);

  EXPECT_LE(win[2][5].y(), -75.0);
  EXPECT_LT((win[2][5] - clean[5]).norm(), 5.0);
  EXPECT_LT((win[2][4] - clean[4]).norm(), 35.0);
}

TEST(PosePipelineTest, VrmRigLoadFkAndGlbRoundtrip) {
  const char* vrm_env = std::getenv("MARIONETTE_TEST_VRM");
  if (vrm_env == nullptr || !std::filesystem::exists(vrm_env)) {
    GTEST_SKIP() << "MARIONETTE_TEST_VRM not set or missing";
  }

  vrm_rig rig;
  ASSERT_TRUE(rig.load_from_file(vrm_env));
  EXPECT_GE(rig.num_nodes(), 55u);
  EXPECT_GE(rig.idx().hips, 0);
  EXPECT_GE(rig.idx().spine_chain.size(), 2u);
  EXPECT_GE(rig.idx().neck_head_chain.size(), 2u);
  EXPECT_FALSE(rig.shoe_vertices()[0].empty());
  EXPECT_FALSE(rig.shoe_vertices()[1].empty());

  std::vector<Eigen::Matrix3d> local_rot(rig.num_nodes(), Eigen::Matrix3d::Identity());
  std::vector<Eigen::Matrix3d> world_rot;
  std::vector<Eigen::Vector3d> world_pos;
  const Eigen::Vector3d hips_pos = rig.rest()[static_cast<size_t>(rig.idx().hips)];
  rig.fk(local_rot, hips_pos, world_rot, world_pos);
  EXPECT_LT((world_pos[static_cast<size_t>(rig.idx().hips)] - hips_pos).norm(), 1e-9);

  const auto viewer_nodes = rig.to_viewer_node_transforms(local_rot, hips_pos);
  EXPECT_EQ(viewer_nodes.size(), rig.num_nodes());

  const auto tmp_glb = std::filesystem::temp_directory_path() / "marionette_test_roundtrip.glb";
  std::vector<vrm_pose_frame_t> frames(3);
  for (int i = 0; i < 3; ++i) {
    frames[i].local_rot = local_rot;
    frames[i].root_pos = hips_pos + Eigen::Vector3d(0.0, 0.01 * i, 0.0);
    frames[i].blink = (i == 1) ? 0.5 : 0.0;
  }
  ASSERT_TRUE(rig.save_glb(tmp_glb.string(), "UnitTestClip", frames, k_fps));
  ASSERT_TRUE(std::filesystem::exists(tmp_glb));
  EXPECT_GT(std::filesystem::file_size(tmp_glb), 1024u);

  auto check_clip = [&](const char* name, double duration) {
    std::ifstream ifs(tmp_glb, std::ios::binary);
    char hdr[12];
    ASSERT_TRUE(ifs.read(hdr, 12));
    EXPECT_EQ(std::string(hdr, 4), "glTF");
    uint32_t json_len = 0;
    char chunk_type[4];
    ASSERT_TRUE(ifs.read(reinterpret_cast<char*>(&json_len), 4));
    ASSERT_TRUE(ifs.read(chunk_type, 4));
    EXPECT_EQ(std::string(chunk_type, 4), "JSON");
    std::string json_str(json_len, '\0');
    ASSERT_TRUE(ifs.read(json_str.data(), json_len));
    const auto doc = nlohmann::json::parse(json_str);
    ASSERT_TRUE(doc.contains("animations"));
    ASSERT_EQ(doc["animations"].size(), 1u);
    EXPECT_EQ(doc["animations"][0]["name"], name);
    const auto input = doc["animations"][0]["samplers"][0]["input"].get<int>();
    EXPECT_NEAR(doc["accessors"][input]["max"][0].get<double>(), duration, 1e-6);
  };
  check_clip("UnitTestClip", 2.0 / k_fps);

  // Epoch timestamps must be converted to elapsed seconds before narrowing to float.
  frames[0].timestamp_us = 1752416840082000LL;
  frames[1].timestamp_us = *frames[0].timestamp_us + 33000;
  frames[2].timestamp_us = *frames[0].timestamp_us + 1033000;
  ASSERT_TRUE(rig.save_glb(tmp_glb.string(), "GapClip", frames, k_fps));
  check_clip("GapClip", 1.033);
  std::filesystem::remove(tmp_glb);
}

TEST(PosePipelineTest, PrimitiveMotionSolverSyntheticSequence) {
  const char* vrm_env = std::getenv("MARIONETTE_TEST_VRM");
  if (vrm_env == nullptr || !std::filesystem::exists(vrm_env)) {
    GTEST_SKIP() << "MARIONETTE_TEST_VRM not set or missing";
  }

  vrm_rig rig;
  ASSERT_TRUE(rig.load_from_file(vrm_env));
  const auto cams = make_synthetic_ring_cameras(5);
  primitive_motion_solver solver(cams, rig, true, true);

  const int num_frames = 30;
  double total_ms = 0.0;
  std::vector<Eigen::Matrix3d> world_rot;
  std::vector<Eigen::Vector3d> world_pos;

  auto make_observation = [&](int f, int track_id = 0) {
    tracked_observation_t obs;
    obs.frame_number = static_cast<uint64_t>(f);
    obs.timestamp_us = static_cast<int64_t>(static_cast<double>(f) * 1e6 / k_fps);
    obs.track_id = track_id;
    obs.body_3d_mm = make_standing_body_mm(static_cast<double>(f) / k_fps);
    if (track_id != 0) {
      // Turn and walk half a metre during a gap in tracking.
      for (auto& joint : obs.body_3d_mm) {
        joint = Eigen::Vector3d(joint.z() + 500.0, joint.y(), -joint.x());
      }
    }
    obs.points_133.resize(cams.size());
    obs.corrected_body_uv.resize(cams.size());
    obs.corrected_body_score.resize(cams.size());
    obs.sync_delta_ms.assign(cams.size(), 0.0);
    obs.dropped_views.assign(cams.size(), false);

    for (size_t v = 0; v < cams.size(); ++v) {
      for (auto& kp : obs.points_133[v]) kp = Eigen::Vector3d(nan_d(), nan_d(), 0.0);
      for (int j = 0; j < k_num_body_joints; ++j) {
        const Eigen::Vector2d uv = cams[v].project(obs.body_3d_mm[j]);
        obs.points_133[v][static_cast<size_t>(k_body_rtm_indices[j])] =
            Eigen::Vector3d(uv.x(), uv.y(), 0.92);
        obs.corrected_body_uv[v][j] = uv;
        obs.corrected_body_score[v][j] = 0.92;
      }
    }

    return obs;
  };

  auto incomplete = make_observation(0);
  incomplete.body_3d_mm[0] = incomplete.body_3d_mm[6] = nan_vec3();
  EXPECT_FALSE(solver.try_step(incomplete));
  EXPECT_EQ(solver.frames_received(), 0u);

  for (int f = 0; f < num_frames; ++f) {
    const auto obs = make_observation(f);
    const auto t0 = std::chrono::steady_clock::now();
    const auto solved = solver.step(obs);
    const auto t1 = std::chrono::steady_clock::now();
    total_ms += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() * 1e-3;

    ASSERT_EQ(solved.local_rot.size(), rig.num_nodes());
    EXPECT_TRUE(is_finite_vec3(solved.root_pos));
    for (size_t k = 0; k < rig.num_nodes(); ++k) {
      const Eigen::Matrix3d& R = solved.local_rot[k];
      EXPECT_TRUE(R.allFinite());
      EXPECT_LT((R.transpose() * R - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(), 1e-5);
      EXPECT_GT(R.determinant(), 0.99);
    }

    // Check floor clearance across shoe sole vertices.
    rig.fk(solved.local_rot, solved.root_pos, world_rot, world_pos);
    double min_y = 1e9;
    for (int side = 0; side < 2; ++side) {
      const int fn = rig.idx().foot[side];
      const Eigen::Matrix3d& Rf = world_rot[static_cast<size_t>(fn)];
      const Eigen::Vector3d& pf = world_pos[static_cast<size_t>(fn)];
      for (const auto& sv : rig.shoe_vertices()[side]) {
        min_y = std::min(min_y, (pf + Rf * sv).y());
      }
    }
    EXPECT_GE(min_y, -1e-4);
  }

  const double mean_ms = total_ms / static_cast<double>(num_frames);
  std::cout << "[test_pose_pipeline] 30-frame synthetic mean solve time: " << mean_ms
            << " ms/frame\n";
  EXPECT_LT(mean_ms, 15.0);

  const auto before = solver.step(make_observation(num_frames));
  const auto returned = make_observation(2 * num_frames, 1);
  const auto after = solver.step(returned);
  EXPECT_EQ(solver.frames_received(), 1u);
  EXPECT_TRUE(after.heading.isApprox(before.heading));
  EXPECT_DOUBLE_EQ(after.scale, before.scale);
  const Eigen::Vector3d delta = after.root_pos - before.root_pos;
  EXPECT_NEAR(std::hypot(delta.x(), delta.z()), 0.5 * before.scale, 0.06);

  // Only an explicit reset should establish a new coordinate system.
  solver.reset();
  const auto fresh = solver.step(returned);
  EXPECT_FALSE(fresh.heading.isApprox(before.heading));
  EXPECT_LT(std::hypot(fresh.root_pos.x(), fresh.root_pos.z()), 0.06);
}

TEST(IrPlaybackTest, TracksOneChestWhenUpperBodyMarkersDisappear) {
  model_data model;
  model.load(
      (std::filesystem::path(__FILE__).parent_path().parent_path() / "data/TrackingModel.json")
          .string());
  frame_data_t complete{};
  for (const auto& point : model.objects) complete.markers.push_back(point.position);
  const auto instance = detect_model(model, complete);
  ASSERT_EQ(instance.clusters.size(), 15u);
  std::set<std::string> names;
  for (const auto& cluster : instance.clusters) names.insert(cluster.cluster.name);
  EXPECT_EQ(names.size(), 15u);
  EXPECT_EQ(names.count("Chest"), 1u);

  frame_data_t partial{};
  for (const auto& p : complete.markers) {
    if (p.y < 0.85f) partial.markers.push_back(p);
  }
  ASSERT_GE(partial.markers.size(), 10u);
  motion_tracker tracker;
  tracker.track_frame(model, complete, instance);
  tracker.track_frame(model, partial, instance);
  tracker.track_frame(model, complete, instance);
  const auto poses = compute_pose(tracker.keyframe_clusters, tracker.params);
  ASSERT_EQ(poses.size(), 15u);
  for (const auto& pose : poses) {
    for (int c = 0; c < 4; ++c) {
      for (int r = 0; r < 4; ++r) EXPECT_TRUE(std::isfinite(pose[c][r]));
    }
  }
}

TEST(IrPlaybackTest, ReceivesCaptureTimesAndEmptyMarkerFrames) {
  class service final : public stargazer::Sensor::Service {
   public:
    grpc::Status SubscribeSphere(grpc::ServerContext*, const stargazer::SubscribeRequest* request,
                                 grpc::ServerWriter<stargazer::SphereMessage>* writer) override {
      EXPECT_EQ(request->name(), "sphere");
      stargazer::SphereMessage frame;
      frame.set_timestamp(1664832131105LL);
      frame.add_values()->mutable_point()->set_x(0.25);
      writer->Write(frame);
      frame.clear_values();
      frame.set_timestamp(1664832131149LL);
      writer->Write(frame);
      return grpc::Status::OK;
    }
  } sensor;
  int port = 0;
  grpc::ServerBuilder builder;
  builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
  builder.RegisterService(&sensor);
  auto server = builder.BuildAndStart();
  ASSERT_TRUE(server);
  marionette::app::ir_marker_stream stream("127.0.0.1:" + std::to_string(port));
  marionette::app::marker_frame_t frame;
  const volatile std::sig_atomic_t stop = 0;
  ASSERT_TRUE(stream.next(frame, false, stop));
  EXPECT_EQ(frame.frame_number, 0u);
  EXPECT_EQ(frame.timestamp_ms, 1664832131105.0);
  ASSERT_EQ(frame.markers.size(), 1u);
  EXPECT_FLOAT_EQ(frame.markers[0].x, 0.25f);
  ASSERT_TRUE(stream.next(frame, false, stop));
  EXPECT_EQ(frame.frame_number, 1u);
  EXPECT_EQ(frame.timestamp_ms, 1664832131149.0);
  EXPECT_TRUE(frame.markers.empty());
  EXPECT_FALSE(stream.next(frame, false, stop));
}
