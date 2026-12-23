#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "alignment.hpp"
#include "datafill/baselines.hpp"

namespace datafill {
namespace {

using Eigen::Index;

/// Mean distance between every two markers over the frames where both are measured, or
/// infinity if there are none.
Eigen::MatrixXd meanDistances(const Sequence& s) {
    const auto markers = static_cast<Index>(s.markers());
    Eigen::MatrixXd distances = Eigen::MatrixXd::Zero(markers, markers);
    for (std::size_t a = 0; a < s.markers(); ++a) {
        for (std::size_t b = a + 1; b < s.markers(); ++b) {
            double sum = 0;
            std::size_t count = 0;
            for (std::size_t t = 0; t < s.frames(); ++t) {
                if (!s.valid(t, a) || !s.valid(t, b)) continue;
                sum += static_cast<double>(length(s.point(t, a) - s.point(t, b)));
                ++count;
            }
            const double mean = count > 0 ? sum / static_cast<double>(count) : std::numeric_limits<double>::infinity();
            distances(static_cast<Index>(a), static_cast<Index>(b)) = distances(static_cast<Index>(b), static_cast<Index>(a)) = mean;
        }
    }
    return distances;
}

/// The leading principal directions, as columns, and how many of them reach `share` of the
/// sum of singular values.
struct Components {
    Eigen::MatrixXd directions;
    Index wanted;
};

Components principalComponents(const Eigen::MatrixXd& covariance, double share) {
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(covariance);
    const Eigen::VectorXd singular = solver.eigenvalues().cwiseMax(0.0).cwiseSqrt().reverse();
    double sum = 0;
    Index wanted = 0;
    while (wanted < singular.size() && sum < share * singular.sum()) sum += singular[wanted++];
    return {solver.eigenvectors().rowwise().reverse(), std::max<Index>(wanted, 1)};
}

/// Fills one gap of `target`. Returns nothing if too little is visible to go on.
std::optional<std::vector<Vec3>> fillGap(const Sequence& input, std::size_t target, const Gap& gap,
                                         const Eigen::MatrixXd& distances, const WeightedPcaConfig& config) {
    const auto row = distances.row(static_cast<Index>(target));
    double total = 0;
    std::size_t reachable = 0;
    for (std::size_t m = 0; m < input.markers(); ++m) {
        if (m == target || !std::isfinite(row[static_cast<Index>(m)])) continue;
        total += row[static_cast<Index>(m)];
        ++reachable;
    }
    if (reachable == 0) return std::nullopt;
    const double nearby = config.neighbourhood * total / static_cast<double>(reachable);

    // Helpers must be visible for the whole gap, and at the measured frames beside it. A
    // helper with gaps elsewhere costs training frames, so it has to be close.
    const std::size_t from = gap.begin > 0 ? gap.begin - 1 : gap.begin, to = std::min(gap.end + 1, input.frames());
    std::vector<std::size_t> helpers;
    for (std::size_t m = 0; m < input.markers(); ++m) {
        if (m == target || !std::isfinite(row[static_cast<Index>(m)])) continue;
        bool visible = true, complete = true;
        for (std::size_t t = 0; t < input.frames() && visible; ++t) {
            if (input.valid(t, m)) continue;
            complete = false;
            visible = t < from || t >= to;
        }
        if (visible && (complete || row[static_cast<Index>(m)] <= nearby)) helpers.push_back(m);
    }
    std::sort(helpers.begin(), helpers.end(), [&](std::size_t a, std::size_t b) {
        return row[static_cast<Index>(a)] < row[static_cast<Index>(b)];
    });

    // Train on the frames where the target and every helper are measured. If there are too
    // few, do without the furthest helpers.
    std::vector<std::size_t> training;
    for (;; helpers.pop_back()) {
        if (helpers.size() < 3) return std::nullopt;
        training.clear();
        for (std::size_t t = 0; t < input.frames(); ++t) {
            if (input.valid(t, target) &&
                std::all_of(helpers.begin(), helpers.end(), [&](std::size_t m) { return input.valid(t, m); })) {
                training.push_back(t);
            }
        }
        if (training.size() >= 2 * (helpers.size() + 1) * 3) break;
    }

    const auto count = static_cast<Index>(helpers.size());
    Eigen::VectorXd weights(count + 1);  // The target comes last.
    for (Index i = 0; i < count; ++i) {
        const double d = row[static_cast<Index>(helpers[static_cast<std::size_t>(i)])] / config.sigmaMm;
        weights[i] = std::exp(-d * d / 2);
    }
    weights[count] = config.targetWeight;

    // Express each frame relative to the helpers' own position and facing.
    const auto helperPose = [&](std::size_t t) {
        Eigen::Matrix3Xd pose(3, count);
        for (Index i = 0; i < count; ++i) pose.col(i) = toEigen(input.point(t, helpers[static_cast<std::size_t>(i)]));
        return pose;
    };
    const Eigen::VectorXd pull = weights.head(count) / weights.head(count).sum();
    Eigen::Matrix3Xd reference = helperPose(training[training.size() / 2]);
    reference.colwise() -= Eigen::Vector3d(reference * pull);
    struct Local {
        Eigen::Vector3d centre;
        Eigen::Matrix3d rotation;  ///< World to local.
        Eigen::Matrix3Xd pose;
    };
    const auto localise = [&](std::size_t t) {
        Local local;
        local.pose = helperPose(t);
        local.centre = local.pose * pull;
        local.pose.colwise() -= local.centre;
        local.rotation = config.removeRotation
                             ? bestRotation(local.pose * pull.asDiagonal() * reference.transpose(), 1e-6)
                             : Eigen::Matrix3d::Identity();
        local.pose = (local.rotation * local.pose).eval();
        return local;
    };

    const Index columns = (count + 1) * 3;
    Eigen::MatrixXd data(static_cast<Index>(training.size()), columns);
    for (std::size_t i = 0; i < training.size(); ++i) {
        const Local local = localise(training[i]);
        data.row(static_cast<Index>(i)).head(count * 3) = local.pose.reshaped().transpose();
        data.row(static_cast<Index>(i)).tail(3) =
            (local.rotation * (toEigen(input.point(training[i], target)) - local.centre)).transpose();
    }
    const Eigen::RowVectorXd mean = data.colwise().mean();
    Eigen::RowVectorXd scale(columns);
    for (Index c = 0; c < columns; ++c) scale[c] = weights[c / 3];
    data = ((data.rowwise() - mean).array().rowwise() * scale.array()).matrix();

    // One set of components from everything, and one with the target blanked out, as it is in
    // the gap. A frame is read in the second set and written out in the first.
    const Eigen::MatrixXd covariance = data.transpose() * data;
    Eigen::MatrixXd blanked = covariance;
    blanked.rightCols(3).setZero();
    blanked.bottomRows(3).setZero();
    const Components full = principalComponents(covariance, config.explained), partial = principalComponents(blanked, config.explained);
    const Index rank = std::max(full.wanted, partial.wanted);
    const auto p = full.directions.leftCols(rank), q = partial.directions.leftCols(rank);
    const Eigen::MatrixXd toTarget = q * (q.transpose() * p) * p.bottomRows(3).transpose() / config.targetWeight;

    const auto estimate = [&](const Local& local) -> Eigen::Vector3d {
        Eigen::RowVectorXd values = Eigen::RowVectorXd::Zero(columns);
        values.head(count * 3) = (local.pose.reshaped().transpose() - mean.head(count * 3)).cwiseProduct(scale.head(count * 3));
        return (values * toTarget + mean.tail(3)).transpose();
    };
    // The estimate misses the measured points slightly. Blend that offset across the gap.
    const auto miss = [&](std::size_t t) -> Eigen::Vector3d {
        const Local local = localise(t);
        return local.rotation * (toEigen(input.point(t, target)) - local.centre) - estimate(local);
    };
    const Eigen::Vector3d before = miss(gap.begin > 0 ? gap.begin - 1 : gap.end);
    const Eigen::Vector3d after = miss(gap.end < input.frames() ? gap.end : gap.begin - 1);
    std::vector<Vec3> filled;
    for (std::size_t t = gap.begin; t < gap.end; ++t) {
        const double u = static_cast<double>(t + 1 - gap.begin) / static_cast<double>(gap.end + 1 - gap.begin);
        const Local local = localise(t);
        filled.push_back(fromEigen(local.rotation.transpose() * (estimate(local) + before * (1 - u) + after * u) + local.centre));
    }
    return filled;
}

}  // namespace

void WeightedPcaFiller::predict(const Sequence& input, Sequence& output) const {
    const Sequence linear = LinearFiller().fill(input);
    const Eigen::MatrixXd distances = meanDistances(input);
    for (std::size_t m = 0; m < input.markers(); ++m) {
        for (const Gap& gap : findGaps(input, m)) {
            if (gap.end - gap.begin == input.frames()) continue;  // Never measured.
            const auto filled = fillGap(input, m, gap, distances, config_);
            for (std::size_t t = gap.begin; t < gap.end; ++t) {
                output.setPoint(t, m, filled ? (*filled)[t - gap.begin] : linear.point(t, m));
            }
        }
    }
}

}  // namespace datafill
