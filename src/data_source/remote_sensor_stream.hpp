#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <glm/gtx/quaternion.hpp>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "sensor.grpc.pb.h"

namespace grpc {
class ClientContext;
}

namespace marionette::data_source {

struct channel_credentials_options {
  bool use_tls = false;
  std::string ca_cert_path = "../data/ca.crt";
  std::string client_cert_path = "../data/client.crt";
  std::string client_key_path = "../data/client.key";
};

class remote_sensor_stream {
 public:
  explicit remote_sensor_stream(std::string endpoint, channel_credentials_options creds = {});
  ~remote_sensor_stream();

  void subscribe_sphere(const std::string& name,
                        std::function<void(const std::vector<glm::vec3>&)> callback);
  // Capture timestamp in milliseconds and the reconstructed marker positions in metres.
  void subscribe_sphere_frames(const std::string& name,
                               std::function<void(int64_t, std::vector<glm::vec3>)> callback);
  void subscribe_quat(const std::string& name,
                      std::function<void(const std::vector<glm::quat>&)> callback);
  void subscribe_calibration(const std::string& name,
                             std::function<void(const stargazer::CalibrationSnapshot&)> callback);
  void subscribe_pose_primitives(
      const stargazer::PosePrimitiveSubscribeRequest& request,
      std::function<void(const stargazer::PosePrimitiveFrame&)> callback);

  void stop();

 private:
  void register_context(grpc::ClientContext* ctx);
  void unregister_context(grpc::ClientContext* ctx);

  std::unique_ptr<stargazer::Sensor::Stub> stub_;
  std::mutex ctx_mtx_;
  std::vector<grpc::ClientContext*> active_contexts_;
  std::atomic_bool stopped_{false};
};

}  // namespace marionette::data_source
