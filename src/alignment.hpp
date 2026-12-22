#pragma once

#include <Eigen/Dense>

#include "datafill/sequence.hpp"

namespace datafill {

inline Eigen::Vector3d toEigen(Vec3 v) { return {v.x, v.y, v.z}; }

inline Vec3 fromEigen(const Eigen::Vector3d& v) {
    return {static_cast<float>(v.x()), static_cast<float>(v.y()), static_cast<float>(v.z())};
}

/// The rotation R that best maps centred points a onto centred points b, given the
/// sum of weight * a * b^T (Kabsch algorithm).
///
/// `priorWeight` pulls very slightly towards no rotation. It only matters where the points
/// leave the rotation undetermined, such as when they lie on a line.
inline Eigen::Matrix3d bestRotation(const Eigen::Matrix3d& covariance, double priorWeight) {
    const Eigen::Matrix3d h = covariance + priorWeight * Eigen::Matrix3d::Identity();
    const Eigen::JacobiSVD<Eigen::Matrix3d, Eigen::ComputeFullU | Eigen::ComputeFullV> svd(h);
    Eigen::Vector3d signs(1, 1, 1);
    if ((svd.matrixV() * svd.matrixU().transpose()).determinant() < 0) signs.z() = -1;
    return svd.matrixV() * signs.asDiagonal() * svd.matrixU().transpose();
}

}  // namespace datafill
