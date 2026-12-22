#include "remote_sensor_stream.hpp"

#include <grpc/grpc.h>
#include <grpcpp/channel.h>
#include <grpcpp/client_context.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

#include <algorithm>
#include <fstream>
#include <stdexcept>

#include "sensor.grpc.pb.h"

namespace marionette::data_source {

static std::string read_text_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::in);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open certificate file: " + path);
  }
  return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

static std::shared_ptr<grpc::ChannelCredentials> create_channel_credentials(
    const channel_credentials_options& opts) {
  if (opts.use_tls) {
    grpc::SslCredentialsOptions ssl_opts;
    ssl_opts.pem_root_certs = read_text_file(opts.ca_cert_path);
    ssl_opts.pem_cert_chain = read_text_file(opts.client_cert_path);
    ssl_opts.pem_private_key = read_text_file(opts.client_key_path);
    return grpc::SslCredentials(ssl_opts);
  }
  return grpc::InsecureChannelCredentials();
}

static std::shared_ptr<grpc::Channel> create_sensor_channel(
    const std::string& endpoint, const channel_credentials_options& creds) {
  grpc::ChannelArguments args;
  args.SetMaxReceiveMessageSize(32 * 1024 * 1024);
  args.SetMaxSendMessageSize(32 * 1024 * 1024);
  return grpc::CreateCustomChannel(endpoint, create_channel_credentials(creds), args);
}

remote_sensor_stream::remote_sensor_stream(std::string endpoint, channel_credentials_options creds)
    : stub_(stargazer::Sensor::NewStub(create_sensor_channel(endpoint, creds))) {}

remote_sensor_stream::~remote_sensor_stream() { stop(); }

void remote_sensor_stream::register_context(grpc::ClientContext* ctx) {
  std::lock_guard<std::mutex> lock(ctx_mtx_);
  if (stopped_.load()) {
    ctx->TryCancel();
  } else {
    active_contexts_.push_back(ctx);
  }
}

void remote_sensor_stream::unregister_context(grpc::ClientContext* ctx) {
  std::lock_guard<std::mutex> lock(ctx_mtx_);
  active_contexts_.erase(std::remove(active_contexts_.begin(), active_contexts_.end(), ctx),
                         active_contexts_.end());
}

void remote_sensor_stream::stop() {
  stopped_.store(true);
  std::lock_guard<std::mutex> lock(ctx_mtx_);
  for (auto* ctx : active_contexts_) {
    ctx->TryCancel();
  }
}

void remote_sensor_stream::subscribe_sphere(
    const std::string& name, std::function<void(const std::vector<glm::vec3>&)> callback) {
  subscribe_sphere_frames(name, [&](int64_t, const auto& markers) { callback(markers); });
}

void remote_sensor_stream::subscribe_sphere_frames(
    const std::string& name, std::function<void(int64_t, std::vector<glm::vec3>)> callback) {
  grpc::ClientContext context;
  register_context(&context);
  stargazer::SubscribeRequest request;
  request.set_name(name);

  std::unique_ptr<grpc::ClientReader<stargazer::SphereMessage>> reader(
      stub_->SubscribeSphere(&context, request));

  stargazer::SphereMessage response;
  while (!stopped_.load() && reader->Read(&response)) {
    std::vector<glm::vec3> markers;
    markers.reserve(static_cast<std::size_t>(response.values_size()));
    for (int i = 0; i < response.values_size(); i++) {
      const auto& sphere = response.values(i);
      markers.push_back(glm::vec3(static_cast<float>(sphere.point().x()),
                                  static_cast<float>(sphere.point().y()),
                                  static_cast<float>(sphere.point().z())));
    }
    callback(response.timestamp(), std::move(markers));
  }
  const grpc::Status status = reader->Finish();
  unregister_context(&context);
  if (!status.ok() && !stopped_.load() && status.error_code() != grpc::StatusCode::CANCELLED) {
    throw std::runtime_error("subscribe_sphere rpc failed: " + status.error_message());
  }
}

void remote_sensor_stream::subscribe_quat(
    const std::string& name, std::function<void(const std::vector<glm::quat>&)> callback) {
  grpc::ClientContext context;
  register_context(&context);
  stargazer::SubscribeRequest request;
  request.set_name(name);

  std::unique_ptr<grpc::ClientReader<stargazer::QuatMessage>> reader(
      stub_->SubscribeQuat(&context, request));

  stargazer::QuatMessage response;
  while (!stopped_.load() && reader->Read(&response)) {
    std::vector<glm::quat> quats;
    quats.reserve(static_cast<std::size_t>(response.values_size()));
    for (int i = 0; i < response.values_size(); i++) {
      const auto& quat = response.values(i);
      quats.push_back(glm::quat(static_cast<float>(quat.w()), static_cast<float>(quat.x()),
                                static_cast<float>(quat.y()), static_cast<float>(quat.z())));
    }
    callback(quats);
  }
  const grpc::Status status = reader->Finish();
  unregister_context(&context);
  if (!status.ok() && !stopped_.load() && status.error_code() != grpc::StatusCode::CANCELLED) {
    throw std::runtime_error("subscribe_quat rpc failed: " + status.error_message());
  }
}

void remote_sensor_stream::subscribe_calibration(
    const std::string& name, std::function<void(const stargazer::CalibrationSnapshot&)> callback) {
  grpc::ClientContext context;
  register_context(&context);
  stargazer::SubscribeRequest request;
  request.set_name(name);

  std::unique_ptr<grpc::ClientReader<stargazer::CalibrationSnapshot>> reader(
      stub_->SubscribeCalibration(&context, request));

  stargazer::CalibrationSnapshot snapshot;
  while (!stopped_.load() && reader->Read(&snapshot)) {
    callback(snapshot);
  }
  const grpc::Status status = reader->Finish();
  unregister_context(&context);
  if (!status.ok() && !stopped_.load() && status.error_code() != grpc::StatusCode::CANCELLED &&
      status.error_code() != grpc::StatusCode::UNAVAILABLE) {
    throw std::runtime_error("subscribe_calibration rpc failed: " + status.error_message());
  }
}

void remote_sensor_stream::subscribe_pose_primitives(
    const stargazer::PosePrimitiveSubscribeRequest& request,
    std::function<void(const stargazer::PosePrimitiveFrame&)> callback) {
  grpc::ClientContext context;
  register_context(&context);

  std::unique_ptr<grpc::ClientReader<stargazer::PosePrimitiveFrame>> reader(
      stub_->SubscribePosePrimitives(&context, request));

  stargazer::PosePrimitiveFrame frame;
  while (!stopped_.load() && reader->Read(&frame)) {
    callback(frame);
  }
  const grpc::Status status = reader->Finish();
  unregister_context(&context);
  if (!status.ok() && !stopped_.load() && status.error_code() != grpc::StatusCode::CANCELLED &&
      status.error_code() != grpc::StatusCode::UNAVAILABLE) {
    throw std::runtime_error("subscribe_pose_primitives rpc failed: " + status.error_message());
  }
}

}  // namespace marionette::data_source
