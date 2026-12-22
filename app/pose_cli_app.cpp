#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "humanoid_retargeter.hpp"
#include "pose_primitive.hpp"
#include "pose_primitive_tracker.hpp"
#include "remote_sensor_stream.hpp"
#include "vrm_rig.hpp"

namespace {

using namespace marionette::core;
using namespace marionette::data_source;
using namespace marionette::tracking;
using namespace marionette::pose_estimation;

std::atomic_bool g_stop_requested{false};
std::mutex g_stream_ptr_mtx;
remote_sensor_stream* g_active_stream = nullptr;

void signal_handler(int) {
  g_stop_requested.store(true);
  std::lock_guard<std::mutex> lock(g_stream_ptr_mtx);
  if (g_active_stream != nullptr) {
    g_active_stream->stop();
  }
}

struct cli_options_t {
  std::string endpoint = "127.0.0.1:50051";
  std::string vrm_path;
  std::string output_glb;
  std::string output_dump;
  std::string clip_name = "Marionette_CPP";
  std::string recording;
  std::string dataset = "Marionette_CPP";
  std::string primary_camera;
  size_t max_frames = 0;
  double connect_timeout_s = 30.0;
  bool refined = true;
  bool smoothing = true;
  channel_credentials_options creds;
};

void print_usage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " --vrm <path.vrm> [options]\n"
            << "Options:\n"
            << "  --endpoint <host:port>    Stargazer gRPC endpoint (default: 127.0.0.1:50051)\n"
            << "  --vrm <path>              Path to target VRM 0.x avatar file (required)\n"
            << "  --output-glb <path>       Write baked glTF 2.0 animation .glb on exit\n"
            << "  --output-dump <path>      Write binary pose dump (MPD1) for evaluation\n"
            << "  --clip-name <name>        Animation clip name (default: Marionette_CPP)\n"
            << "  --recording <name>        Recording identifier stored in GLB copyright\n"
            << "  --dataset <name>          Dataset label stored in GLB copyright\n"
            << "  --primary-camera <name>   Camera name used to select primary person\n"
            << "  --max-frames <N>          Stop cleanly after solving N frames (0 = unlimited)\n"
            << "  --connect-timeout-s <sec> Calibration connect timeout seconds (default: 30)\n"
            << "  --no-refined              Disable 16-frame banded BA refinement\n"
            << "  --no-smoothing            Disable adaptive motion filters\n"
            << "  --tls                     Enable mTLS gRPC channel credentials\n"
            << "  --ca-cert <path>          TLS CA certificate path\n"
            << "  --client-cert <path>      TLS client certificate path\n"
            << "  --client-key <path>       TLS client private key path\n";
}

bool parse_args(int argc, char** argv, cli_options_t& opt) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](std::string& dst) -> bool {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << arg << "\n";
        return false;
      }
      dst = argv[++i];
      return true;
    };

    if (arg == "--endpoint") {
      if (!need_value(opt.endpoint)) return false;
    } else if (arg == "--vrm") {
      if (!need_value(opt.vrm_path)) return false;
    } else if (arg == "--output-glb") {
      if (!need_value(opt.output_glb)) return false;
    } else if (arg == "--output-dump") {
      if (!need_value(opt.output_dump)) return false;
    } else if (arg == "--clip-name") {
      if (!need_value(opt.clip_name)) return false;
    } else if (arg == "--recording") {
      if (!need_value(opt.recording)) return false;
    } else if (arg == "--dataset") {
      if (!need_value(opt.dataset)) return false;
    } else if (arg == "--primary-camera") {
      if (!need_value(opt.primary_camera)) return false;
    } else if (arg == "--max-frames") {
      std::string val;
      if (!need_value(val)) return false;
      opt.max_frames = static_cast<size_t>(std::stoull(val));
    } else if (arg == "--connect-timeout-s") {
      std::string val;
      if (!need_value(val)) return false;
      opt.connect_timeout_s = std::stod(val);
    } else if (arg == "--no-refined") {
      opt.refined = false;
    } else if (arg == "--no-smoothing") {
      opt.smoothing = false;
    } else if (arg == "--tls") {
      opt.creds.use_tls = true;
    } else if (arg == "--ca-cert") {
      if (!need_value(opt.creds.ca_cert_path)) return false;
    } else if (arg == "--client-cert") {
      if (!need_value(opt.creds.client_cert_path)) return false;
    } else if (arg == "--client-key") {
      if (!need_value(opt.creds.client_key_path)) return false;
    } else if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return false;
    }
  }
  if (opt.vrm_path.empty()) {
    std::cerr << "--vrm is required.\n";
    return false;
  }
  return true;
}

struct dump_frame_t {
  solved_pose_t pose;
  std::array<uint8_t, 10> hand_inferred{};
  std::vector<float> sync_delta_ms;
  std::vector<float> body_uvs;  // [num_cams * 12 * 3]
};

template <typename T>
void write_pod(std::ofstream& ofs, const T& val) {
  ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

bool write_pose_dump(const std::string& path, size_t num_nodes, size_t num_cams,
                     const std::vector<dump_frame_t>& records) {
  if (records.empty()) return false;
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path());
  }
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open()) return false;

  const char magic[4] = {'M', 'P', 'D', '1'};
  ofs.write(magic, 4);
  const uint32_t nf = static_cast<uint32_t>(records.size());
  const uint32_t nn = static_cast<uint32_t>(num_nodes);
  const uint32_t nc = static_cast<uint32_t>(num_cams);
  write_pod(ofs, nf);
  write_pod(ofs, nn);
  write_pod(ofs, nc);
  write_pod(ofs, k_fps);
  write_pod(ofs, records.front().pose.scale);

  double heading_rm[9];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      heading_rm[r * 3 + c] = records.front().pose.heading(r, c);
    }
  }
  ofs.write(reinterpret_cast<const char*>(heading_rm), sizeof(heading_rm));

  std::vector<float> local_buf(num_nodes * 9);
  for (const auto& rec : records) {
    write_pod(ofs, rec.pose.frame_number);
    write_pod(ofs, rec.pose.timestamp_us);

    double xyz_buf[k_num_body_joints * 3];
    double body_buf[k_num_body_joints * 3];
    uint8_t miss_buf[k_num_body_joints];
    for (int j = 0; j < k_num_body_joints; ++j) {
      for (int c = 0; c < 3; ++c) {
        xyz_buf[j * 3 + c] = rec.pose.xyz_mm[j](c);
        body_buf[j * 3 + c] = rec.pose.body_canon_m[j](c);
      }
      miss_buf[j] = rec.pose.missing[j] ? 1 : 0;
    }
    ofs.write(reinterpret_cast<const char*>(xyz_buf), sizeof(xyz_buf));
    ofs.write(reinterpret_cast<const char*>(body_buf), sizeof(body_buf));

    const double root_buf[3] = {rec.pose.root_pos.x(), rec.pose.root_pos.y(),
                                rec.pose.root_pos.z()};
    ofs.write(reinterpret_cast<const char*>(root_buf), sizeof(root_buf));
    write_pod(ofs, rec.pose.blink);

    const uint8_t lock_buf[2] = {static_cast<uint8_t>(rec.pose.lock[0] ? 1 : 0),
                                 static_cast<uint8_t>(rec.pose.lock[1] ? 1 : 0)};
    const uint8_t pivot_buf[2] = {static_cast<uint8_t>(rec.pose.pivot[0] ? 1 : 0),
                                  static_cast<uint8_t>(rec.pose.pivot[1] ? 1 : 0)};
    ofs.write(reinterpret_cast<const char*>(lock_buf), sizeof(lock_buf));
    ofs.write(reinterpret_cast<const char*>(pivot_buf), sizeof(pivot_buf));
    ofs.write(reinterpret_cast<const char*>(miss_buf), sizeof(miss_buf));
    ofs.write(reinterpret_cast<const char*>(rec.hand_inferred.data()), rec.hand_inferred.size());

    for (size_t k = 0; k < num_nodes; ++k) {
      const Eigen::Matrix3d& R = rec.pose.local_rot[k];
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          local_buf[k * 9 + r * 3 + c] = static_cast<float>(R(r, c));
        }
      }
    }
    ofs.write(reinterpret_cast<const char*>(local_buf.data()),
              static_cast<std::streamsize>(local_buf.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(rec.sync_delta_ms.data()),
              static_cast<std::streamsize>(rec.sync_delta_ms.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(rec.body_uvs.data()),
              static_cast<std::streamsize>(rec.body_uvs.size() * sizeof(float)));
  }

  return ofs.good();
}

}  // namespace

int main(int argc, char** argv) {
  cli_options_t opt;
  if (!parse_args(argc, argv, opt)) {
    print_usage(argv[0]);
    return 1;
  }

  std::signal(SIGINT, signal_handler);
  std::signal(SIGTERM, signal_handler);

  vrm_rig rig;
  if (!rig.load_from_file(opt.vrm_path)) {
    std::cerr << "[marionette_pose_cli] Failed to load VRM rig: " << opt.vrm_path << "\n";
    return 1;
  }
  std::cout << "[marionette_pose_cli] Loaded VRM rig (" << rig.num_nodes() << " nodes, "
            << rig.humanoid_bone_nodes().size() << " humanoid bones, " << rig.idx().skirt_hem.size()
            << " skirt nodes, " << rig.idx().hair_chains.size() << " hair chains)\n";

  remote_sensor_stream stream(opt.endpoint, opt.creds);
  {
    std::lock_guard<std::mutex> lock(g_stream_ptr_mtx);
    g_active_stream = &stream;
  }

  // Step 1: Subscribe to CalibrationSnapshot and wait until the first valid snapshot arrives.
  std::mutex calib_mtx;
  std::condition_variable calib_cv;
  std::vector<calibrated_camera_t> cameras;
  uint64_t calib_version = 0;
  bool calib_ready = false;

  const auto deadline =
      std::chrono::steady_clock::now() +
      std::chrono::milliseconds(static_cast<int64_t>(opt.connect_timeout_s * 1000.0));

  std::thread calib_thread([&]() {
    while (!g_stop_requested.load()) {
      stream.subscribe_calibration("calibration", [&](const stargazer::CalibrationSnapshot& snap) {
        if (snap.cameras_size() == 0) return;
        auto decoded = decode_calibration_snapshot(snap);
        {
          std::lock_guard<std::mutex> lock(calib_mtx);
          if (!calib_ready) {
            cameras = std::move(decoded);
            calib_version = snap.version();
            calib_ready = true;
          }
        }
        calib_cv.notify_all();
      });
      if (g_stop_requested.load() || calib_ready) break;
      if (std::chrono::steady_clock::now() >= deadline) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    calib_cv.notify_all();
  });

  {
    std::unique_lock<std::mutex> lock(calib_mtx);
    calib_cv.wait_until(lock, deadline, [&]() { return calib_ready || g_stop_requested.load(); });
  }

  if (!calib_ready) {
    std::cerr << "[marionette_pose_cli] Timed out waiting for calibration from " << opt.endpoint
              << "\n";
    g_stop_requested.store(true);
    stream.stop();
    if (calib_thread.joinable()) calib_thread.join();
    return 1;
  }

  std::cout << "[marionette_pose_cli] Calibration v" << calib_version << " received ("
            << cameras.size() << " cameras:";
  for (const auto& cam : cameras) {
    std::cout << " " << cam.name;
  }
  std::cout << ")\n" << std::flush;

  // Step 2: Subscribe to PosePrimitiveFrame stream and run tracker + causal solver.
  pose_primitive_tracker tracker(cameras, 10, opt.primary_camera);
  primitive_motion_solver solver(cameras, rig, opt.refined, opt.smoothing);

  std::vector<vrm_pose_frame_t> glb_frames;
  std::vector<dump_frame_t> dump_records;
  std::vector<double> solve_ms;
  const bool keep_glb = !opt.output_glb.empty();
  const bool keep_dump = !opt.output_dump.empty();

  stargazer::PosePrimitiveSubscribeRequest req;
  req.set_name("pose_primitives");
  req.set_include_2d(true);
  req.set_include_3d(true);

  const auto wall_start = std::chrono::steady_clock::now();
  size_t raw_received = 0;
  size_t solved_count = 0;

  stream.subscribe_pose_primitives(req, [&](const stargazer::PosePrimitiveFrame& pb) {
    if (g_stop_requested.load()) return;
    ++raw_received;

    const auto t0 = std::chrono::steady_clock::now();
    const auto frame = decode_pose_primitive_frame(pb, cameras);
    const auto obs = tracker.update(frame);
    if (!obs.has_value()) {
      return;
    }
    auto result = solver.try_step(*obs);
    if (!result) return;
    auto& solved = *result;
    const auto t1 = std::chrono::steady_clock::now();
    const double dt_ms =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() * 1e-3;
    solve_ms.push_back(dt_ms);
    ++solved_count;

    if (keep_glb) {
      glb_frames.push_back(solved.to_vrm_frame());
    }
    if (keep_dump) {
      dump_frame_t rec;
      for (int d = 0; d < k_num_hand_digits; ++d) {
        rec.hand_inferred[static_cast<size_t>(d)] =
            obs->left_hand.digit_inferred[static_cast<size_t>(d)] ? 1 : 0;
        rec.hand_inferred[static_cast<size_t>(5 + d)] =
            obs->right_hand.digit_inferred[static_cast<size_t>(d)] ? 1 : 0;
      }
      rec.sync_delta_ms.resize(cameras.size(), std::numeric_limits<float>::quiet_NaN());
      for (size_t ci = 0; ci < cameras.size() && ci < obs->sync_delta_ms.size(); ++ci) {
        rec.sync_delta_ms[ci] = static_cast<float>(obs->sync_delta_ms[ci]);
      }
      rec.body_uvs.resize(cameras.size() * k_num_body_joints * 3,
                          std::numeric_limits<float>::quiet_NaN());
      for (size_t ci = 0; ci < cameras.size() && ci < obs->points_133.size(); ++ci) {
        for (int j = 0; j < k_num_body_joints; ++j) {
          const auto& kp = obs->points_133[ci][static_cast<size_t>(k_body_rtm_indices[j])];
          const size_t base = (ci * k_num_body_joints + static_cast<size_t>(j)) * 3;
          rec.body_uvs[base + 0] = static_cast<float>(kp.x());
          rec.body_uvs[base + 1] = static_cast<float>(kp.y());
          rec.body_uvs[base + 2] = static_cast<float>(kp.z());
        }
      }
      rec.pose = std::move(solved);
      dump_records.push_back(std::move(rec));
    }

    if (solved_count % 500 == 0) {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
      std::cout << "[marionette_pose_cli] solved " << solved_count << " frames (" << std::fixed
                << std::setprecision(1)
                << (static_cast<double>(solved_count) / std::max(1e-6, elapsed))
                << " fps, last solve " << std::setprecision(2) << dt_ms << " ms)\n"
                << std::flush;
    }

    if (opt.max_frames > 0 && solved_count >= opt.max_frames) {
      g_stop_requested.store(true);
      stream.stop();
    }
  });

  g_stop_requested.store(true);
  stream.stop();
  if (calib_thread.joinable()) calib_thread.join();

  {
    std::lock_guard<std::mutex> lock(g_stream_ptr_mtx);
    g_active_stream = nullptr;
  }

  const double wall_sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();

  if (solve_ms.empty()) {
    std::cerr << "[marionette_pose_cli] No poses were solved (raw_received=" << raw_received
              << ").\n";
    return 1;
  }

  std::vector<double> sorted_ms = solve_ms;
  std::sort(sorted_ms.begin(), sorted_ms.end());
  const double mean_ms =
      std::accumulate(solve_ms.begin(), solve_ms.end(), 0.0) / static_cast<double>(solve_ms.size());
  const double median_ms = sorted_ms[sorted_ms.size() / 2];
  const double p95_ms = sorted_ms[std::min(sorted_ms.size() - 1, (sorted_ms.size() * 95) / 100)];
  const double max_ms = sorted_ms.back();

  std::cout << "[marionette_pose_cli] Done: raw_received=" << raw_received
            << " solved=" << solved_count << " wall_s=" << std::fixed << std::setprecision(2)
            << wall_sec
            << " wall_fps=" << (static_cast<double>(solved_count) / std::max(1e-6, wall_sec))
            << " solve_ms(mean=" << mean_ms << ", median=" << median_ms << ", p95=" << p95_ms
            << ", max=" << max_ms << ")\n";

  if (keep_glb) {
    const std::filesystem::path p(opt.output_glb);
    if (p.has_parent_path()) {
      std::filesystem::create_directories(p.parent_path());
    }
    if (!rig.save_glb(opt.output_glb, opt.clip_name, glb_frames, k_fps, opt.recording,
                      opt.dataset)) {
      std::cerr << "[marionette_pose_cli] Failed to save GLB: " << opt.output_glb << "\n";
      return 1;
    }
    std::cout << "[marionette_pose_cli] Saved GLB: " << opt.output_glb << " (" << glb_frames.size()
              << " frames)\n";
  }

  if (keep_dump) {
    if (!write_pose_dump(opt.output_dump, rig.num_nodes(), cameras.size(), dump_records)) {
      std::cerr << "[marionette_pose_cli] Failed to save dump: " << opt.output_dump << "\n";
      return 1;
    }
    std::cout << "[marionette_pose_cli] Saved dump: " << opt.output_dump << " ("
              << dump_records.size() << " frames)\n";
  }

  return 0;
}
