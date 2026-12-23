#include <algorithm>
#include <cmath>
#include <vector>

#include "alignment.hpp"
#include "datafill/baselines.hpp"

namespace datafill {
namespace {

using Pose = Eigen::Matrix<double, 3, Eigen::Dynamic>;  ///< One column per marker.

/// Position and orientation of the whole body in one frame.
struct BodyFrame {
    Eigen::Vector3d centre;
    Eigen::Matrix3d rotation;  ///< World to body.
};

/// Removes body position and orientation by aligning every frame to `reference`, which
/// is then replaced by the average aligned pose. Returns one row per frame, holding
/// x, y, z of each marker in turn.
Eigen::MatrixXd alignFrames(const std::vector<Pose>& poses, Pose& reference, std::vector<BodyFrame>& bodies) {
    const Eigen::Index markers = reference.cols();
    Eigen::MatrixXd rows(static_cast<Eigen::Index>(poses.size()), markers * 3);
    Pose sum = Pose::Zero(3, markers);
    for (std::size_t t = 0; t < poses.size(); ++t) {
        BodyFrame& body = bodies[t];
        body.centre = poses[t].rowwise().mean();
        const Pose centred = poses[t].colwise() - body.centre;
        body.rotation = bestRotation(centred * reference.transpose(), static_cast<double>(markers));
        const Pose aligned = body.rotation * centred;
        sum += aligned;
        rows.row(static_cast<Eigen::Index>(t)) = aligned.reshaped().transpose();
    }
    reference = sum / static_cast<double>(poses.size());
    return rows;
}

/// Fewest components explaining the requested variance. Eigenvalues are in increasing order.
Eigen::Index chooseRank(const Eigen::VectorXd& eigenvalues, double explainedVariance) {
    const double wanted = explainedVariance * eigenvalues.sum();
    double sum = 0;
    Eigen::Index rank = 0;
    while (rank < eigenvalues.size() && sum < wanted) sum += eigenvalues[eigenvalues.size() - ++rank];
    return std::max<Eigen::Index>(rank, 1);
}

/// Projects every row onto the principal components. `measured` is 1 or 0 per value.
///
/// Components come only from pairs of values measured in the same frame, so errors in the
/// current estimate of the missing values are not learned as if they were motion.
Eigen::MatrixXd reconstruct(const Eigen::MatrixXd& data, const Eigen::MatrixXd& measured, double explainedVariance) {
    const Eigen::RowVectorXd mean =
        data.cwiseProduct(measured).colwise().sum().cwiseQuotient(measured.colwise().sum());
    const Eigen::MatrixXd centred = data.rowwise() - mean;
    const Eigen::MatrixXd known = centred.cwiseProduct(measured);
    const Eigen::MatrixXd pairs = (measured.transpose() * measured).cwiseMax(1.0);
    const Eigen::MatrixXd covariance = (known.transpose() * known).cwiseQuotient(pairs);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(covariance);
    const Eigen::Index rank = chooseRank(solver.eigenvalues().cwiseMax(0.0), explainedVariance);
    const Eigen::MatrixXd components = solver.eigenvectors().rightCols(rank);
    return ((centred * components) * components.transpose()).rowwise() + mean;
}

struct MissingRun {
    std::size_t marker;
    Eigen::Index column;  ///< First of the marker's three columns in the data matrix.
    Gap gap;
};

}  // namespace

void PcaFiller::predict(const Sequence& input, Sequence& output) const {
    const Sequence linear = LinearFiller().fill(input);
    if (input.frames() == 0) return;

    std::vector<std::size_t> markers;  // Those measured at least once.
    for (std::size_t m = 0; m < input.markers(); ++m) {
        if (linear.valid(0, m)) markers.push_back(m);
    }
    if (markers.empty()) return;

    std::vector<Pose> poses(input.frames(), Pose(3, static_cast<Eigen::Index>(markers.size())));
    std::vector<MissingRun> missing;
    std::size_t missingPoints = 0;
    for (std::size_t i = 0; i < markers.size(); ++i) {
        for (std::size_t t = 0; t < input.frames(); ++t) {
            poses[t].col(static_cast<Eigen::Index>(i)) = toEigen(linear.point(t, markers[i]));
        }
        for (const Gap& gap : findGaps(input, markers[i])) {
            missing.push_back({markers[i], static_cast<Eigen::Index>(i * 3), gap});
            missingPoints += gap.end - gap.begin;
        }
    }
    if (missing.empty()) return;

    Eigen::MatrixXd measured = Eigen::MatrixXd::Ones(static_cast<Eigen::Index>(input.frames()),
                                                     static_cast<Eigen::Index>(markers.size() * 3));
    for (const MissingRun& run : missing) {
        measured.block(static_cast<Eigen::Index>(run.gap.begin), run.column,
                       static_cast<Eigen::Index>(run.gap.end - run.gap.begin), 3).setZero();
    }

    std::vector<BodyFrame> bodies(input.frames());
    Pose reference = poses.front().colwise() - poses.front().rowwise().mean();
    alignFrames(poses, reference, bodies);  // Replaces the first frame by the average pose.
    for (std::size_t iteration = 0; iteration < config_.maxIterations; ++iteration) {
        const Eigen::MatrixXd data = alignFrames(poses, reference, bodies);
        const Eigen::MatrixXd fitted = reconstruct(data, measured, config_.explainedVariance);

        // The fit misses the measured points slightly. Blend that offset across each gap so
        // the filled track meets them. Doing it on every pass matters: otherwise each marker
        // jumps where its gap starts, which disturbs the fit of every other marker there.
        double change = 0;
        for (const MissingRun& run : missing) {
            const auto miss = [&](std::size_t frame) -> Eigen::RowVector3d {
                const auto row = static_cast<Eigen::Index>(frame);
                return data.block<1, 3>(row, run.column) - fitted.block<1, 3>(row, run.column);
            };
            const auto [begin, end] = run.gap;
            const Eigen::RowVector3d before = miss(begin > 0 ? begin - 1 : end);
            const Eigen::RowVector3d after = miss(end < input.frames() ? end : begin - 1);
            for (std::size_t t = begin; t < end; ++t) {
                const double u = static_cast<double>(t + 1 - begin) / static_cast<double>(end + 1 - begin);
                const auto row = static_cast<Eigen::Index>(t);
                const Eigen::RowVector3d value =
                    fitted.block<1, 3>(row, run.column) + before * (1 - u) + after * u;
                change += (value - data.block<1, 3>(row, run.column)).squaredNorm();
                poses[t].col(run.column / 3) = bodies[t].rotation.transpose() * value.transpose() + bodies[t].centre;
            }
        }
        if (std::sqrt(change / static_cast<double>(missingPoints)) < config_.toleranceMm) break;
    }

    for (const MissingRun& run : missing) {
        for (std::size_t t = run.gap.begin; t < run.gap.end; ++t) {
            output.setPoint(t, run.marker, fromEigen(poses[t].col(run.column / 3)));
        }
    }
}

std::vector<std::unique_ptr<Filler>> allBaselines() {
    std::vector<std::unique_ptr<Filler>> fillers;
    fillers.push_back(std::make_unique<HoldFiller>());
    fillers.push_back(std::make_unique<LinearFiller>());
    fillers.push_back(std::make_unique<CubicFiller>());
    fillers.push_back(std::make_unique<RigidFiller>());
    fillers.push_back(std::make_unique<PcaFiller>());
    fillers.push_back(std::make_unique<WeightedPcaFiller>());
    fillers.push_back(std::make_unique<CombinedFiller>());
    fillers.push_back(std::make_unique<NeighbourFiller>());
    fillers.push_back(std::make_unique<BlendedFiller>());
    return fillers;
}

}  // namespace datafill
