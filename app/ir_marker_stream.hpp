#pragma once

#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "remote_sensor_stream.hpp"

namespace marionette::app {

struct marker_frame_t {
  uint64_t frame_number = 0;
  double timestamp_ms = 0.0;
  std::vector<glm::vec3> markers;
};

// Read gRPC independently so model detection cannot stall the sender. Keep a
// bounded history for normal tracking and use the latest sample while acquiring.
class ir_marker_stream {
 public:
  explicit ir_marker_stream(const std::string& endpoint)
      : stream_(endpoint), reader_([this] { receive(); }) {}

  ~ir_marker_stream() {
    stream_.stop();
    reader_.join();
  }

  bool next(marker_frame_t& frame, bool acquiring, const volatile std::sig_atomic_t& stop) {
    std::unique_lock lock(mutex_);
    while (queue_.empty() && !finished_ && !stop) {
      ready_.wait_for(lock, std::chrono::milliseconds(100));
    }
    if (stop) return false;
    if (queue_.empty()) {
      if (error_) std::rethrow_exception(error_);
      return false;
    }
    if (acquiring) {
      skipped_ += queue_.size() - 1;
      frame = std::move(queue_.back());
      queue_.clear();
    } else {
      frame = std::move(queue_.front());
      queue_.pop_front();
    }
    return true;
  }

  size_t skipped() const {
    std::lock_guard lock(mutex_);
    return skipped_;
  }

 private:
  void receive() {
    std::exception_ptr error;
    try {
      uint64_t number = 0;
      stream_.subscribe_sphere_frames(
          "sphere", [&](int64_t timestamp, std::vector<glm::vec3> markers) {
            std::lock_guard lock(mutex_);
            if (queue_.size() == k_capacity) {
              queue_.pop_front();
              ++skipped_;
            }
            queue_.push_back({number++, static_cast<double>(timestamp), std::move(markers)});
            ready_.notify_one();
          });
    } catch (...) {
      error = std::current_exception();
    }
    std::lock_guard lock(mutex_);
    error_ = error;
    finished_ = true;
    ready_.notify_one();
  }

  static constexpr size_t k_capacity = 180;  // Two seconds of IR20 at 90 Hz.
  data_source::remote_sensor_stream stream_;
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<marker_frame_t> queue_;
  bool finished_ = false;
  size_t skipped_ = 0;
  std::exception_ptr error_;
  std::thread reader_;
};

}  // namespace marionette::app
