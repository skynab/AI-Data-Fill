#pragma once

#include <Eigen/Dense>

#include "datafill/bones.hpp"

namespace datafill {

inline Eigen::Quaterniond toEigen(const Rotation& r) { return {r.w, r.x, r.y, r.z}; }
inline Rotation fromEigen(const Eigen::Quaterniond& q) { return {q.w(), q.x(), q.y(), q.z()}; }

}  // namespace datafill
