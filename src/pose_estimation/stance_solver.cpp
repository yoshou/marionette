#include "stance_solver.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>

#include "so3_utils.hpp"

namespace marionette::pose_estimation {

using namespace marionette::core;

namespace {
constexpr double k_rest_ankle_height = 0.085;
}  // namespace

stance_solver::stance_solver(const vrm_rig& rig, bool smoothing)
    : rig_(rig), smoothing_(smoothing) {
  if (smoothing_) {
    filter_ = std::make_unique<leg_filter>();
  }

  const auto& idx = rig_.idx();
  const auto& bind = rig_.bind();
  for (int s = 0; s < 2; ++s) {
    upper_(s) = bind[static_cast<size_t>(idx.lower_leg[s])].norm();
    lower_(s) = bind[static_cast<size_t>(idx.foot[s])].norm();
  }
  offset_ = 0.5 * (bind[static_cast<size_t>(idx.upper_leg[0])] +
                   bind[static_cast<size_t>(idx.upper_leg[1])]);

  double mean_min_y = 0.0;
  for (int s = 0; s < 2; ++s) {
    const auto& shoe = rig_.shoe_vertices()[s];
    double best_score = 1e30;
    double min_y = 1e30;
    Eigen::Vector3d best_toe = Eigen::Vector3d::Zero();
    for (const auto& p : shoe) {
      if (p.y() + p.z() < best_score) {
        best_score = p.y() + p.z();
        best_toe = p;
      }
      min_y = std::min(min_y, p.y());
    }
    toes_[s] = best_toe;
    mean_min_y += 0.5 * min_y;
  }
  neutral_ = 0.0016 - mean_min_y;
}

void stance_solver::reset(bool keep_origin) {
  if (filter_) filter_->reset();
  if (!keep_origin) has_origin_ = false;
  has_anchor_ = false;
  flat_ = {false, false};
  flat_heading_.setZero();
  grounded_ = {false, false};
  lost_ = {0, 0};
}

Eigen::Vector2d stance_solver::sole_height(const std::array<Eigen::Matrix3d, 2>& rot) const {
  Eigen::Vector2d low;
  for (int s = 0; s < 2; ++s) {
    const Eigen::RowVector3d ry = rot[s].row(1);
    double min_y = 1e30;
    for (const auto& p : rig_.shoe_vertices()[s]) {
      min_y = std::min(min_y, ry.dot(p));
    }
    low(s) = 0.0016 - min_y;
  }
  return low;
}

leg_filter::state_vec_t stance_solver::project(const leg_filter::state_vec_t& target,
                                               const Eigen::Vector2d& low,
                                               const std::array<bool, 2>& grounded,
                                               const Eigen::Vector2d& trust,
                                               const Eigen::Matrix3d& pelvis) const {
  const auto& idx = rig_.idx();
  const auto& bind = rig_.bind();
  const std::array<Eigen::Vector3d, 2> hip_rel = {
      bind[static_cast<size_t>(idx.upper_leg[0])] - offset_,
      bind[static_cast<size_t>(idx.upper_leg[1])] - offset_,
  };

  leg_filter::state_vec_t variance;
  variance << 5, 11, 5, 55, 14, 32, 14, 14, 32, 14, 22, 22;
  variance = variance.cwiseProduct(variance);
  for (int s = 0; s < 2; ++s) {
    if (grounded[s]) {
      variance.segment<3>(4 + 3 * s).setZero();
    }
    variance(10 + s) /= (trust(s) * trust(s));
  }

  leg_filter::state_vec_t q = target;
  const double min_bend = 2.0 * M_PI / 180.0;

  for (int iter = 0; iter < 6; ++iter) {
    const Eigen::Matrix3d basis = pelvis * axis_angle_rot(k_axis_z, q(3));
    Eigen::Matrix<double, 2, 12> jac = Eigen::Matrix<double, 2, 12>::Zero();
    Eigen::Vector2d error;

    for (int s = 0; s < 2; ++s) {
      const Eigen::Vector3d v = q.segment<3>(0) + basis * hip_rel[s] - q.segment<3>(4 + 3 * s);
      const Eigen::Vector3d dir = unit_vec(v);
      const double a = upper_(s);
      const double b = lower_(s);
      const double reach = std::sqrt(a * a + b * b + 2.0 * a * b * std::cos(q(10 + s)));
      error(s) = v.norm() - reach;

      jac.block<1, 3>(s, 0) = dir.transpose();
      jac(s, 3) = dir.dot(basis * k_axis_z.cross(hip_rel[s]));
      jac.block<1, 3>(s, 4 + 3 * s) = -dir.transpose();
      jac(s, 10 + s) = a * b * std::sin(q(10 + s)) / reach;
    }

    if (error.cwiseAbs().maxCoeff() < 1e-7) {
      break;
    }

    Eigen::Matrix<double, 2, 12> weighted = jac;
    for (int c = 0; c < 12; ++c) {
      weighted.col(c) *= variance(c);
    }
    const Eigen::Matrix2d lhs = weighted * jac.transpose() + 1e-8 * Eigen::Matrix2d::Identity();
    const Eigen::Vector2d step = lhs.ldlt().solve(error);
    q -= weighted.transpose() * step;

    if (std::abs(q(3)) > 0.12) {
      q(3) = std::clamp(q(3), -0.12, 0.12);
      variance(3) = 0.0;
    }
    for (int s = 0; s < 2; ++s) {
      const int y_idx = 5 + 3 * s;
      if (q(y_idx) <= low(s)) {
        variance(y_idx) = 0.0;
        q(y_idx) = low(s);
      }
      const int b_idx = 10 + s;
      if (q(b_idx) <= min_bend) {
        variance(b_idx) = 0.0;
        q(b_idx) = min_bend;
      }
    }
  }
  return q;
}

void stance_solver::update(std::vector<Eigen::Matrix3d>& local, Eigen::Vector3d& root,
                           const std::array<Eigen::Vector3d, k_num_body_joints>& body,
                           const std::array<bool, 2>& lock, const std::array<bool, 2>& pivot,
                           double scale) {
  const auto& idx = rig_.idx();
  const auto& bind = rig_.bind();
  const int hips_id = idx.hips;
  const int spine0_id = idx.spine_chain[0];

  const Eigen::Matrix3d old = local[static_cast<size_t>(hips_id)];
  std::array<Eigen::Matrix3d, 2> thigh, shin, feet;
  std::array<Eigen::Vector3d, 2> upper_v, lower_v, ankle;

  for (int s = 0; s < 2; ++s) {
    thigh[s] = old * local[static_cast<size_t>(idx.upper_leg[s])];
    shin[s] = thigh[s] * local[static_cast<size_t>(idx.lower_leg[s])];
    feet[s] = shin[s] * local[static_cast<size_t>(idx.foot[s])];
    upper_v[s] = thigh[s] * bind[static_cast<size_t>(idx.lower_leg[s])];
    lower_v[s] = shin[s] * bind[static_cast<size_t>(idx.foot[s])];
    ankle[s] = root + old * bind[static_cast<size_t>(idx.upper_leg[s])] + upper_v[s] + lower_v[s];
  }

  std::array<bool, 2> grounded = {lock[0] || pivot[0], lock[1] || pivot[1]};
  Eigen::Vector2d measured;
  for (int s = 0; s < 2; ++s) {
    const int jh = (s == 0) ? 3 : 9;
    const int jk = (s == 0) ? 4 : 10;
    const int ja = (s == 0) ? 5 : 11;
    measured(s) = angle_between_rad(body[jk] - body[jh], body[ja] - body[jk]);
  }

  const std::array<Eigen::Vector3d, 2> src = {body[3], body[9]};
  const Eigen::Vector3d center = 0.5 * (src[0] + src[1]);
  if (!has_origin_) {
    origin_ = center;
    has_origin_ = true;
  }
  Eigen::Vector3d mid = scale * (center - origin_);
  mid.y() = neutral_ + scale * (center.y() - k_rest_ankle_height);

  Eigen::Vector2d ratio, trust;
  for (int s = 0; s < 2; ++s) {
    const int jk = (s == 0) ? 4 : 10;
    const int ja = (s == 0) ? 5 : 11;
    const double len = (body[jk] - src[s]).norm() + (body[ja] - body[jk]).norm();
    ratio(s) = scale * len / (upper_(s) + lower_(s));
    trust(s) = std::clamp(1.0 - 7.0 * std::max(0.0, 0.97 - ratio(s)), 0.08, 1.0);
  }

  const double roll = std::asin(std::clamp(unit_vec(src[1] - src[0]).y(), -1.0, 1.0));
  const double delta = std::clamp(roll, -0.3, 0.3) - std::asin(std::clamp(old(1, 0), -1.0, 1.0));
  Eigen::Matrix3d pelvis = old * axis_angle_rot(k_axis_z, delta);
  const Eigen::Vector3d up = unit_vec(0.5 * (body[0] + body[6]) - center);
  const Eigen::Vector3d target_y = 0.37 * k_axis_y + 0.63 * up;
  pelvis = pelvis * axis_angle_rot(k_axis_x, std::atan2(pelvis.col(2).dot(target_y),
                                                        pelvis.col(1).dot(target_y)));

  Eigen::Vector2d heading, pitch, twist;
  std::array<Eigen::Matrix3d, 2> tilt;
  for (int s = 0; s < 2; ++s) {
    heading(s) = std::atan2(feet[s](0, 2), feet[s](2, 2));
    pitch(s) = std::atan2(-feet[s](1, 2), feet[s](1, 1));
    const Eigen::Vector3d ray = unit_vec(upper_v[s] + lower_v[s]);
    const Eigen::Vector3d front = unit_vec(perp_vec(-old.col(2), ray));
    const Eigen::Vector3d pole = unit_vec(perp_vec(upper_v[s], ray));
    twist(s) = std::clamp(std::atan2(ray.dot(front.cross(pole)), front.dot(pole)), -1.15, 1.15);
    tilt[s] = axis_angle_rot(k_axis_x, pitch(s));
  }

  Eigen::Vector2d low = sole_height(tilt);
  const Eigen::Vector2d height(body[5].y(), body[11].y());
  Eigen::Vector2d gap(std::max(0.0, height(0) - low(0)), std::max(0.0, height(1) - low(1)));

  for (int s = 0; s < 2; ++s) {
    const double rise = std::clamp((measured(s) - measured(1 - s) - 0.15) * 0.08, 0.0, 0.05);
    gap(s) = std::max(gap(s), std::min(rise, std::max(0.0, height(s) - 0.082)));
  }

  const int support = (height(0) <= height(1)) ? 0 : 1;
  for (int s = 0; s < 2; ++s) {
    const int ja = (s == 0) ? 5 : 11;
    Eigen::Vector3d flat_leg = body[ja] - src[s];
    flat_leg.y() = k_rest_ankle_height - src[s].y();
    const bool unreachable = (scale * flat_leg.norm()) > (upper_(s) + lower_(s));
    if (lock[s] && !pivot[s] && unreachable) {
      gap(s) = std::max(gap(s), height(s) - k_rest_ankle_height);
    }
    grounded[s] = grounded[s] && ((gap(s) < 0.016) || (pivot[s] && gap(s) < 0.08));
  }
  if (gap(support) < 0.046 && (lock[support] || pivot[support])) {
    grounded[support] = true;
  }

  std::array<Eigen::Matrix3d, 2> rot;
  for (int s = 0; s < 2; ++s) {
    if (flat_[s] && grounded[s] && !pivot[s]) {
      heading(s) = flat_heading_(s);
    }
    rot[s] = axis_angle_rot(k_axis_y, heading(s)) * tilt[s];
    if (grounded[s]) {
      ankle[s] += (feet[s] - rot[s]) * toes_[s];
    }
  }

  if ((src[1] - src[0]).norm() > 1e-6) {
    for (int s = 0; s < 2; ++s) {
      const int ja = (s == 0) ? 5 : 11;
      const Eigen::Vector3d hip_rel = bind[static_cast<size_t>(idx.upper_leg[s])] - offset_;
      const Eigen::Vector3d aligned = mid + pelvis * hip_rel + scale * (body[ja] - src[s]);
      ankle[s].x() += 0.56 * (aligned.x() - ankle[s].x());
      ankle[s].z() += 0.56 * (aligned.z() - ankle[s].z());
    }
  } else {
    mid = root + old * offset_;
  }

  std::array<Eigen::Vector3d, 2> tip, observed;
  for (int s = 0; s < 2; ++s) {
    ankle[s].y() = low(s) + 0.85 * gap(s) + 0.15 * std::max(0.0, ankle[s].y() - low(s));
    tip[s] = rot[s] * toes_[s];
    observed[s] = ankle[s] + tip[s];
    lost_[s] = grounded[s] ? 0 : (lost_[s] + 1);
  }

  if (has_anchor_) {
    for (int s = 0; s < 2; ++s) {
      const double step =
          std::hypot(observed[s].x() - anchor_[s].x(), observed[s].z() - anchor_[s].z());
      if (grounded_[s] && lost_[s] <= 3 && step < 0.09 && gap(s) < 0.014) {
        grounded[s] = true;
      }
      if (grounded[s] && grounded_[s]) {
        ankle[s] = anchor_[s] - tip[s];
      }
    }
  }

  for (int s = 0; s < 2; ++s) {
    ankle[s].y() = grounded[s] ? low(s) : std::max(low(s), ankle[s].y());
    anchor_[s] = ankle[s] + tip[s];
  }
  has_anchor_ = true;

  Eigen::Vector2d bend;
  const double min_b = 2.0 * M_PI / 180.0;
  const double max_b = 170.0 * M_PI / 180.0;
  for (int s = 0; s < 2; ++s) {
    const int ja = (s == 0) ? 5 : 11;
    const double d = scale * (body[ja] - src[s]).norm();
    const double a = upper_(s);
    const double b = lower_(s);
    const double cosine = std::clamp((d * d - a * a - b * b) / (2.0 * a * b), -1.0, 1.0);
    const double geom = std::acos(cosine);
    bend(s) = std::clamp(trust(s) * measured(s) + (1.0 - trust(s)) * geom, min_b, max_b);
  }

  leg_filter::state_vec_t target;
  target << mid.x(), mid.y(), mid.z(), 0.0, ankle[0].x(), ankle[0].y(), ankle[0].z(), ankle[1].x(),
      ankle[1].y(), ankle[1].z(), bend(0), bend(1);
  leg_filter::state_vec_t q = project(target, low, grounded, trust, pelvis);

  if (filter_) {
    leg_filter::state_vec_t source;
    source << center.x() * scale, center.y() * scale, center.z() * scale, 0.0, body[5].x() * scale,
        body[5].y() * scale, body[5].z() * scale, body[11].x() * scale, body[11].y() * scale,
        body[11].z() * scale, bend(0), bend(1);
    leg_filter::angles_mat_t angles;
    angles << heading(0), pitch(0), twist(0), heading(1), pitch(1), twist(1);
    const std::array<bool, 2> flat_now = {grounded[0] && !pivot[0], grounded[1] && !pivot[1]};
    filter_->track(q, source, pelvis, angles, flat_now, ratio);
    for (int s = 0; s < 2; ++s) {
      twist(s) = angles(s, 2);
      rot[s] = axis_angle_rot(k_axis_y, angles(s, 0)) * axis_angle_rot(k_axis_x, angles(s, 1));
    }
    low = sole_height(rot);
    const std::array<Eigen::Vector3d, 2> levers = {rot[0] * toes_[0], rot[1] * toes_[1]};
    const std::array<bool, 2> held = {grounded[0] && grounded_[0], grounded[1] && grounded_[1]};
    filter_->constrain(q, low, levers, grounded, held);
    q = project(q, low, grounded, Eigen::Vector2d::Ones(), pelvis);
  }

  grounded_ = grounded;
  flat_ = {lock[0] && !pivot[0] && grounded[0], lock[1] && !pivot[1] && grounded[1]};
  flat_heading_ = heading;

  const Eigen::Matrix3d hip = pelvis * axis_angle_rot(k_axis_z, q(3));
  root = q.segment<3>(0) - hip * offset_;
  local[static_cast<size_t>(hips_id)] = hip;
  local[static_cast<size_t>(spine0_id)] =
      hip.transpose() * old * local[static_cast<size_t>(spine0_id)];

  for (int s = 0; s < 2; ++s) {
    const Eigen::Vector3d hip_world = root + hip * bind[static_cast<size_t>(idx.upper_leg[s])];
    const Eigen::Vector3d v = q.segment<3>(4 + 3 * s) - hip_world;
    const Eigen::Vector3d direct = unit_vec(v);
    const Eigen::Vector3d forward = unit_vec(perp_vec(-hip.col(2), direct));
    const Eigen::Vector3d pole = axis_angle_rot(direct, twist(s)) * forward;
    const double a = upper_(s);
    const double b = lower_(s);
    const double dist = std::clamp(v.norm(), std::abs(a - b) + 1e-5, a + b - 1e-5);
    const double along = (a * a - b * b + dist * dist) / (2.0 * dist);
    const double away = std::sqrt(std::max(0.0, a * a - along * along));
    const Eigen::Vector3d leg = along * direct + away * pole;
    const Eigen::Matrix3d new_thigh = arc_rot(upper_v[s], leg) * thigh[s];
    const Eigen::Matrix3d new_shin = arc_rot(lower_v[s], direct * dist - leg) * shin[s];
    local[static_cast<size_t>(idx.upper_leg[s])] = hip.transpose() * new_thigh;
    local[static_cast<size_t>(idx.lower_leg[s])] = new_thigh.transpose() * new_shin;
    local[static_cast<size_t>(idx.foot[s])] = new_shin.transpose() * rot[s];
  }
}

}  // namespace marionette::pose_estimation
