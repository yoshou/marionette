#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// clang-format off
#include <glad/glad.h>
#include <GLFW/glfw3.h>
// clang-format on

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/quaternion.hpp>
#include <glm/gtx/transform.hpp>

#include "axis_drawer.hpp"
#include "grid_drawer.hpp"
#include "humanoid_retargeter.hpp"
#include "model_drawer.hpp"
#include "pose_primitive.hpp"
#include "pose_primitive_tracker.hpp"
#include "remote_sensor_stream.hpp"
#include "sphere_drawer.hpp"
#include "viewer.hpp"
#include "vrm_rig.hpp"

namespace {

using namespace marionette::core;
using namespace marionette::data_source;
using namespace marionette::tracking;
using namespace marionette::pose_estimation;

constexpr int k_screen_width = 1600;
constexpr int k_screen_height = 1000;

std::atomic_bool g_exit_flag{false};

struct viewer_options_t {
  std::string endpoint = "127.0.0.1:50051";
  std::string vrm_path;
  std::string primary_camera;
  bool refined = true;
  bool smoothing = true;
  bool show_joints = true;
  channel_credentials_options creds;
};

void print_usage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " --vrm <path.vrm> [options]\n"
            << "Options:\n"
            << "  --endpoint <host:port>   Stargazer gRPC endpoint (default: 127.0.0.1:50051)\n"
            << "  --vrm <path>             Path to VRM 0.x avatar file (required)\n"
            << "  --primary-camera <name>  Camera name used to select primary person\n"
            << "  --no-refined             Disable 16-frame banded BA refinement\n"
            << "  --no-smoothing           Disable adaptive motion filters\n"
            << "  --hide-joints            Hide 3D skeleton joint markers\n"
            << "  --tls                    Enable mTLS gRPC channel credentials\n"
            << "  --ca-cert <path>         TLS CA certificate path\n"
            << "  --client-cert <path>     TLS client certificate path\n"
            << "  --client-key <path>      TLS client private key path\n";
}

bool parse_args(int argc, char** argv, viewer_options_t& opt) {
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
    } else if (arg == "--primary-camera") {
      if (!need_value(opt.primary_camera)) return false;
    } else if (arg == "--no-refined") {
      opt.refined = false;
    } else if (arg == "--no-smoothing") {
      opt.smoothing = false;
    } else if (arg == "--hide-joints") {
      opt.show_joints = false;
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

struct pose_viewer_window : public window_base {
  std::string vrm_path;
  bool show_joints = true;
  std::shared_ptr<azimuth_elevation> view_controller;
  sphere_drawer sphere_drawer_;
  grid_drawer grid_drawer_;
  axis_drawer axis_drawer_;
  std::shared_ptr<model_drawer> model;
  glm::mat4 pvw{1.0f};

  std::mutex state_mtx;
  std::vector<glm::mat4> node_transforms;
  std::vector<glm::vec3> joint_positions;
  float blink_weight = 0.0f;
  bool has_pose = false;

  pose_viewer_window(std::string vrm, bool joints)
      : window_base("Marionette Pose Viewer", k_screen_width, k_screen_height),
        vrm_path(std::move(vrm)),
        show_joints(joints),
        sphere_drawer_(24, 12, false) {}

  void initialize() override {
    window_base::initialize();
    view_controller =
        std::make_shared<azimuth_elevation>(glm::u32vec2(0, 0), glm::u32vec2(width, height));
  }

  void on_close() override {
    g_exit_flag.store(true);
    window_manager::get_instance()->exit();
    window_base::on_close();
  }

  void on_scroll(double x, double y) override {
    if (view_controller) {
      view_controller->scroll(x, y);
    }
  }

  void set_camera(float pos_x, float pos_y, float pos_z, float target_x, float target_y,
                  float target_z) {
    const float fovy = 45.0f;
    const float aspect =
        static_cast<float>(width) / static_cast<float>(std::max<std::size_t>(1, height));
    glViewport(0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height));
    const glm::mat4 proj = glm::perspective(glm::radians(fovy), aspect, 0.1f, 100.0f);
    const glm::mat4 view =
        glm::lookAt(glm::vec3(pos_x, pos_y, pos_z), glm::vec3(target_x, target_y, target_z),
                    glm::vec3(0.0f, 1.0f, 0.0f));
    pvw = proj * view;
  }

  void show() override {
    if (!gladLoadGL()) {
      std::cerr << "[pose_viewer] Failed to load OpenGL extensions.\n";
      std::exit(1);
    }
    window_base::show();
  }

  void update() override {
    if (handle == nullptr) return;

    if (!model) {
      model = std::make_shared<model_drawer>(vrm_path);
      sphere_drawer_.initialize();
      grid_drawer_.initialize();
      axis_drawer_.initialize();
    }

    view_controller->update(mouse_state::get_mouse_state(handle));
    const float radius = std::max(1.2f, view_controller->get_radius());
    // model_drawer flips X and Z, so the avatar faces -Z; view from -Z to see the front.
    const glm::vec3 forward(0.0f, 0.0f, -1.0f);
    const glm::vec3 view_pos =
        glm::rotate(glm::inverse(view_controller->get_rotation_quaternion()), forward * radius);
    set_camera(view_pos.x, view_pos.y + 1.1f, view_pos.z, 0.0f, 1.0f, 0.0f);

    grid_drawer_.draw(pvw);
    axis_drawer_.draw(pvw * glm::scale(glm::vec3(0.25f)));

    std::vector<glm::mat4> local_nodes;
    std::vector<glm::vec3> joints;
    float blink = 0.0f;
    bool valid = false;
    {
      std::lock_guard<std::mutex> lock(state_mtx);
      if (has_pose) {
        local_nodes = node_transforms;
        joints = joint_positions;
        blink = blink_weight;
        valid = true;
      }
    }

    if (valid) {
      model->set_node_transforms(local_nodes);
      model->set_blend_weight("Blink", blink);
    }
    model->draw(pvw);

    if (valid && show_joints) {
      float joint_color[4] = {0.15f, 0.85f, 0.95f, 1.0f};
      for (const auto& pt : joints) {
        sphere_drawer_.draw_with_lines(pvw * glm::translate(pt) * glm::scale(glm::vec3(0.018f)),
                                       joint_color);
      }
    }
  }
};

}  // namespace

int main(int argc, char** argv) {
  viewer_options_t opt;
  if (!parse_args(argc, argv, opt)) {
    print_usage(argv[0]);
    return 1;
  }

  vrm_rig rig;
  if (!rig.load_from_file(opt.vrm_path)) {
    std::cerr << "[pose_viewer] Failed to load VRM rig: " << opt.vrm_path << "\n";
    return 1;
  }

  const auto win_mgr = window_manager::get_instance();
  win_mgr->initialize();

  const auto viewer = std::make_shared<pose_viewer_window>(opt.vrm_path, opt.show_joints);
  const auto rendering_th = std::make_shared<rendering_thread>();
  rendering_th->start(viewer.get());

  remote_sensor_stream stream(opt.endpoint, opt.creds);

  std::thread stream_th([&]() {
    std::vector<calibrated_camera_t> cameras;
    bool calib_ready = false;

    std::thread calib_th([&]() {
      while (!g_exit_flag.load()) {
        stream.subscribe_calibration("calibration",
                                     [&](const stargazer::CalibrationSnapshot& snap) {
                                       if (snap.cameras_size() == 0 || calib_ready) return;
                                       cameras = decode_calibration_snapshot(snap);
                                       calib_ready = true;
                                     });
        if (g_exit_flag.load() || calib_ready) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
      }
    });

    while (!g_exit_flag.load() && !calib_ready) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (g_exit_flag.load() || !calib_ready) {
      stream.stop();
      if (calib_th.joinable()) calib_th.join();
      return;
    }

    pose_primitive_tracker tracker(cameras, 10, opt.primary_camera);
    primitive_motion_solver solver(cameras, rig, opt.refined, opt.smoothing);

    stargazer::PosePrimitiveSubscribeRequest req;
    req.set_name("pose_primitives");
    req.set_include_2d(true);
    req.set_include_3d(true);

    std::vector<Eigen::Matrix3d> world_rot;
    std::vector<Eigen::Vector3d> world_pos;

    while (!g_exit_flag.load()) {
      stream.subscribe_pose_primitives(req, [&](const stargazer::PosePrimitiveFrame& pb) {
        if (g_exit_flag.load()) return;
        const auto frame = decode_pose_primitive_frame(pb, cameras);
        const auto obs = tracker.update(frame);
        if (!obs.has_value()) return;

        const auto result = solver.try_step(*obs);
        if (!result) return;
        const auto& solved = *result;
        auto node_mats = rig.to_viewer_node_transforms(solved.local_rot, solved.root_pos);

        std::vector<glm::vec3> joint_pts;
        if (opt.show_joints) {
          rig.fk(solved.local_rot, solved.root_pos, world_rot, world_pos);
          const auto& idx = rig.idx();
          const int key_nodes[] = {
              idx.hips,         idx.upper_leg[0], idx.lower_leg[0], idx.foot[0],
              idx.upper_leg[1], idx.lower_leg[1], idx.foot[1],      idx.upper_arm[0],
              idx.lower_arm[0], idx.hand[0],      idx.upper_arm[1], idx.lower_arm[1],
              idx.hand[1],
          };
          joint_pts.reserve(13);
          for (int nid : key_nodes) {
            if (nid >= 0 && static_cast<size_t>(nid) < world_pos.size()) {
              const auto& p = world_pos[static_cast<size_t>(nid)];
              // Apply the same X/Z flip as model_drawer so markers overlay the avatar.
              joint_pts.emplace_back(static_cast<float>(-p.x()), static_cast<float>(p.y()),
                                     static_cast<float>(-p.z()));
            }
          }
        }

        std::lock_guard<std::mutex> lock(viewer->state_mtx);
        viewer->node_transforms = std::move(node_mats);
        viewer->joint_positions = std::move(joint_pts);
        viewer->blink_weight = static_cast<float>(solved.blink);
        viewer->has_pose = true;
      });
      if (!g_exit_flag.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
      }
    }

    stream.stop();
    if (calib_th.joinable()) calib_th.join();
  });

  while (!win_mgr->should_close() && !g_exit_flag.load()) {
    win_mgr->handle_event();
  }

  g_exit_flag.store(true);
  stream.stop();
  if (stream_th.joinable()) stream_th.join();

  rendering_th->stop();
  viewer->destroy();
  win_mgr->terminate();
  return 0;
}
