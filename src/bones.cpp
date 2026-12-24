#include "datafill/bones.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

#include "alignment.hpp"
#include "rotations.hpp"

namespace datafill {
namespace {

using Eigen::Quaterniond;
using Eigen::Vector3d;

/// A rotation as an axis scaled by the angle in radians, at most half a turn.
Vector3d toVector(Quaterniond q) {
    if (q.w() < 0) q.coeffs() *= -1;
    const double s = q.vec().norm();
    if (s < 1e-12) return 2 * q.vec();
    return q.vec() * (2 * std::atan2(s, q.w()) / s);
}

Quaterniond fromVector(const Vector3d& v) {
    const double angle = v.norm();
    if (angle < 1e-12) return Quaterniond::Identity();
    return Quaterniond(Eigen::AngleAxisd(angle, v / angle));
}

struct Span {
    std::size_t begin = 0, end = 0;
};

/// The good frames a stretch has to join up with. At least one side has some.
struct Edges {
    bool before = false, after = false;
};

/// One way to fill: how much to learn from the other bones, how much of the speed at the
/// edges to keep, and whether to forget where the bone was, and go by the others alone.
struct Recipe {
    double ridge = 0;   ///< Radians squared. 0 to learn nothing.
    double speed = 1;
    double memory = 0;  ///< Frames after which the edges count half. 0 for never.
};

constexpr std::size_t kSpeedFrames = 3;  ///< Speeds are measured over this many frames.

/// Fills `span` between the rotations either side of it, given by `at(frame)` for `frames` frames.
template <typename At>
std::vector<Quaterniond> bridge(const At& at, std::size_t frames, const Span& span, const Edges& edges, const Recipe& recipe) {
    const std::size_t count = span.end - span.begin;
    const auto length = static_cast<double>(count + 1);
    const Quaterniond start = at(edges.before ? span.begin - 1 : span.end);
    const Quaterniond stop = edges.after ? at(span.end) : start;
    const Vector3d turn = toVector(start.conjugate() * stop);
    Vector3d in = Vector3d::Zero(), out = in;  // Speed at each edge, less the steady part.
    if (edges.before && edges.after) {
        if (span.begin > kSpeedFrames) in = toVector(at(span.begin - 1 - kSpeedFrames).conjugate() * start) / kSpeedFrames * length - turn;
        if (span.end + kSpeedFrames < frames) out = toVector(stop.conjugate() * at(span.end + kSpeedFrames)) / kSpeedFrames * length - turn;
    }
    std::vector<Quaterniond> filled;
    for (std::size_t i = 0; i < count; ++i) {
        const double u = static_cast<double>(i + 1) / length;
        Quaterniond q = start * fromVector(turn * u + recipe.speed * (in * (u * (1 - u) * (1 - u)) - out * (u * u * (1 - u))));
        if (recipe.memory > 0) {
            const double toEdge = static_cast<double>(edges.before && edges.after ? std::min(i + 1, count - i)
                                                      : edges.before              ? i + 1
                                                                                  : count - i);
            q = fromVector(toVector(q) / (1 + std::pow(toEdge / recipe.memory, 2)));
        }
        filled.push_back(q);
    }
    return filled;
}

/// Fills each repaired bone on its own.
void interpolate(const BoneMotion& from, const BoneRepair& repair, double speed, BoneMotion& to) {
    const Span span{repair.begin, repair.end};
    const Edges edges{repair.begin > 0, repair.end < from.frames};
    const auto length = static_cast<double>(repair.end + 1 - repair.begin);
    for (const std::size_t b : repair.bones) {
        const std::vector<Quaterniond> filled =
            bridge([&](std::size_t t) { return toEigen(from.rotations[from.index(t, b)]); }, from.frames, span, edges, {0, speed, 0});
        for (std::size_t t = span.begin; t < span.end; ++t) to.rotations[to.index(t, b)] = fromEigen(filled[t - span.begin]);
        if (from.bones[b].parent >= 0) continue;
        const auto position = [&](std::size_t t) { return toEigen(from.positions[from.index(t, b)]); };
        const Vector3d start = position(edges.before ? span.begin - 1 : span.end), stop = edges.after ? position(span.end) : start;
        Vector3d in = Vector3d::Zero(), out = in;
        if (edges.before && edges.after) {
            if (span.begin > kSpeedFrames) in = (start - position(span.begin - 1 - kSpeedFrames)) / kSpeedFrames * length - (stop - start);
            if (span.end + kSpeedFrames < from.frames) out = (position(span.end + kSpeedFrames) - stop) / kSpeedFrames * length - (stop - start);
        }
        for (std::size_t t = span.begin; t < span.end; ++t) {
            const double u = static_cast<double>(t + 1 - span.begin) / length;
            to.positions[to.index(t, b)] =
                fromEigen(Vector3d(start + (stop - start) * u + speed * (in * (u * (1 - u) * (1 - u)) - out * (u * u * (1 - u)))));
        }
    }
}

std::vector<Recipe> allRecipes() {
    std::vector<Recipe> recipes;
    for (const double ridge : {0.0, 1e-4, 1e-3, 1e-2, 1e-1}) {
        for (const double speed : {0.0, 0.5, 1.0}) {
            for (const double memory : {0.0, 30.0}) recipes.push_back({ridge, speed, memory});
        }
    }
    return recipes;
}

/// Turns of some bones in every frame, as vectors from each bone's usual pose.
struct Turns {
    std::vector<std::size_t> bones;
    std::vector<Quaterniond> usual;
    Eigen::MatrixXd values;  ///< A row per frame, three columns per bone.
};

/// Leaves out bones that turn so far from their usual pose that the vectors would wrap round.
Turns turnsOf(const BoneMotion& motion, const std::vector<std::size_t>& bones, const Span& bad) {
    constexpr double kFarthest = 2.8;  // Radians.
    Turns turns;
    std::vector<Eigen::MatrixXd> columns;
    const auto good = [&](std::size_t t) { return t < bad.begin || t >= bad.end; };
    for (const std::size_t b : bones) {
        const auto rotation = [&](std::size_t t) { return toEigen(motion.rotations[motion.index(t, b)]); };
        const Quaterniond first = rotation(bad.begin > 0 ? 0 : bad.end);
        Eigen::Vector4d sum = Eigen::Vector4d::Zero();
        for (std::size_t t = 0; t < motion.frames; ++t) {
            const Quaterniond q = rotation(t);
            if (good(t)) sum += q.dot(first) < 0 ? -q.coeffs() : q.coeffs();
        }
        if (sum.norm() < 1e-6) continue;
        const Quaterniond usual(Eigen::Vector4d(sum.normalized()));
        Eigen::MatrixXd own(static_cast<Eigen::Index>(motion.frames), 3);
        double farthest = 0;
        for (std::size_t t = 0; t < motion.frames; ++t) {
            const Vector3d v = toVector(usual.conjugate() * rotation(t));
            own.row(static_cast<Eigen::Index>(t)) = v.transpose();
            if (good(t)) farthest = std::max(farthest, v.norm());
        }
        if (farthest > kFarthest) continue;
        turns.bones.push_back(b);
        turns.usual.push_back(usual);
        columns.push_back(std::move(own));
    }
    turns.values.resize(static_cast<Eigen::Index>(motion.frames), static_cast<Eigen::Index>(columns.size() * 3));
    for (std::size_t i = 0; i < columns.size(); ++i) turns.values.middleCols<3>(static_cast<Eigen::Index>(i * 3)) = columns[i];
    return turns;
}

/// Averages each row with those up to `reach` rows away, the nearest counting most.
Eigen::MatrixXd smoothed(const Eigen::MatrixXd& values, Eigen::Index reach) {
    Eigen::MatrixXd result(values.rows(), values.cols());
    for (Eigen::Index t = 0; t < values.rows(); ++t) {
        Eigen::RowVectorXd sum = Eigen::RowVectorXd::Zero(values.cols());
        double total = 0;
        for (Eigen::Index k = std::max<Eigen::Index>(0, t - reach); k <= std::min(values.rows() - 1, t + reach); ++k) {
            const auto weight = static_cast<double>(reach + 1 - std::abs(k - t));
            sum += weight * values.row(k);
            total += weight;
        }
        result.row(t) = sum / total;
    }
    return result;
}

/// Learns from the good frames how the bad bones turn with the good ones. That gives the
/// shape of the motion, and the good frames either side say where it has to join up. How far
/// to trust each part of this is measured by repairing good stretches of the same recording.
void learnFromOthers(const BoneMotion& from, const BoneRepair& repair, const Progress& progress, BoneMotion& to) {
    const Span bad{repair.begin, repair.end};
    std::vector<std::size_t> wrong, others;
    // A bone below a bad one is no help: whatever went wrong above it was often taken up there.
    std::vector<bool> under(from.bones.size(), false);
    for (std::size_t b = 0; b < from.bones.size(); ++b) {
        if (from.bones[b].parent < 0) continue;  // A root turns with the whole body, not with a joint.
        const auto parent = static_cast<std::size_t>(from.bones[b].parent);
        const bool repaired = std::binary_search(repair.bones.begin(), repair.bones.end(), b);
        under[b] = repaired || under[parent];
        if (repaired) wrong.push_back(b);
        else if (!under[b]) others.push_back(b);
    }
    const Turns target = turnsOf(from, wrong, bad);
    if (target.bones.empty()) return;
    // The good bones are good during the repair too, but the learning must not see that.
    const Turns helpers = turnsOf(from, others, {from.frames, from.frames});
    const Eigen::Index features = helpers.values.cols(), outputs = target.values.cols();
    const auto row = [](std::size_t t) { return static_cast<Eigen::Index>(t); };

    // Noise in the other bones would show as jitter in the repaired ones.
    Eigen::MatrixXd x = smoothed(helpers.values, static_cast<Eigen::Index>(std::lround(0.055 * from.frameRate)));
    if (features > 0) x.rowwise() -= x.colwise().mean().eval();
    Eigen::MatrixXd xx = Eigen::MatrixXd::Zero(features, features), xy = Eigen::MatrixXd::Zero(features, outputs);
    const auto add = [&](std::size_t begin, std::size_t end, double sign, Eigen::MatrixXd& square, Eigen::MatrixXd& cross) {
        const auto part = x.middleRows(row(begin), row(end - begin));
        square.noalias() += sign * part.transpose() * part;
        cross.noalias() += sign * part.transpose() * target.values.middleRows(row(begin), row(end - begin));
    };
    add(0, bad.begin, 1, xx, xy);
    add(bad.end, from.frames, 1, xx, xy);
    const auto goodFrames = static_cast<double>(from.frames - (bad.end - bad.begin));

    const std::vector<Recipe> recipes = allRecipes();
    const Edges edges{bad.begin > 0, bad.end < from.frames};
    /// Calls use(recipe, bone, filled rotations) for every recipe and bone.
    const auto fillEachWay = [&](const Span& span, const Eigen::MatrixXd& square, const Eigen::MatrixXd& cross, const auto& use) {
        const std::size_t first = span.begin > kSpeedFrames ? span.begin - 1 - kSpeedFrames : 0;
        const std::size_t last = std::min(from.frames, span.end + kSpeedFrames + 1);
        Eigen::MatrixXd shape = Eigen::MatrixXd::Zero(row(last - first), outputs);
        double solved = 0;
        for (std::size_t r = 0; r < recipes.size(); ++r) {
            if (recipes[r].ridge > 0 && features == 0) continue;
            if (recipes[r].ridge != solved) {
                solved = recipes[r].ridge;
                const Eigen::MatrixXd eased = square + solved * goodFrames * Eigen::MatrixXd::Identity(features, features);
                shape = x.middleRows(row(first), row(last - first)) * eased.llt().solve(cross);
            }
            for (std::size_t b = 0; b < target.bones.size(); ++b) {
                const auto predicted = [&](std::size_t t) -> Quaterniond {
                    return target.usual[b] * fromVector(shape.row(row(t - first)).segment<3>(row(b * 3)).transpose());
                };
                // What is left once the prediction is taken away is small, and easier to bridge.
                const auto left = [&](std::size_t t) -> Quaterniond {
                    return predicted(t).conjugate() * toEigen(from.rotations[from.index(t, target.bones[b])]);
                };
                std::vector<Quaterniond> filled = bridge(left, from.frames, span, edges, recipes[r]);
                for (std::size_t i = 0; i < filled.size(); ++i) filled[i] = predicted(span.begin + i) * filled[i];
                use(r, b, filled);
            }
        }
    };

    // Trials of the same length if there is room, otherwise shorter.
    constexpr std::size_t kTrials = 24, kFewest = 4, kMargin = kSpeedFrames + 1;
    std::vector<Span> trials;
    for (std::size_t span = bad.end - bad.begin; span > 0 && trials.size() < kFewest; span /= 2) {
        std::vector<Span> places;
        const std::size_t step = std::max<std::size_t>(1, span / 2);
        for (std::size_t begin = kMargin; begin + span + kMargin <= from.frames; begin += step) {
            if (begin + span + kMargin <= bad.begin || begin >= bad.end + kMargin) places.push_back({begin, begin + span});
        }
        trials.clear();
        const std::size_t count = std::min(kTrials, places.size());
        for (std::size_t i = 0; i < count; ++i) trials.push_back(places[i * places.size() / count]);
    }
    // By recipe and bone: squared error in the trials.
    Eigen::MatrixXd errors = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(recipes.size()), outputs / 3);
    double samples = 0;
    for (std::size_t i = 0; i < trials.size(); ++i) {
        if (progress && !progress(static_cast<double>(i) / static_cast<double>(trials.size()))) throw Cancelled();
        const Span& trial = trials[i];
        Eigen::MatrixXd square = xx, cross = xy;
        add(trial.begin, trial.end, -1, square, cross);
        fillEachWay(trial, square, cross, [&](std::size_t r, std::size_t b, const std::vector<Quaterniond>& filled) {
            for (std::size_t n = 0; n < filled.size(); ++n) {
                const Quaterniond truth = toEigen(from.rotations[from.index(trial.begin + n, target.bones[b])]);
                errors(row(r), row(b)) += toVector(truth.conjugate() * filled[n]).squaredNorm();
            }
        });
        samples += static_cast<double>(trial.end - trial.begin);
    }

    // Average the recipes, leaning strongly towards those that did best.
    std::vector<std::vector<Eigen::Vector4d>> sums(target.bones.size(), std::vector<Eigen::Vector4d>(bad.end - bad.begin, Eigen::Vector4d::Zero()));
    fillEachWay(bad, xx, xy, [&](std::size_t r, std::size_t b, const std::vector<Quaterniond>& filled) {
        constexpr double kLean = 8;
        constexpr double kNoise = 1e-6;  // Radians squared. Stops a bone that hardly moves from trusting one recipe.
        // Without trials, only bridge smoothly.
        const bool plain = recipes[r].ridge == 0 && recipes[r].speed == 1 && recipes[r].memory == 0;
        const double best = errors.col(row(b)).minCoeff();
        const double weight = samples > 0 ? std::pow((best / samples + kNoise) / (errors(row(r), row(b)) / samples + kNoise), kLean) : plain;
        for (std::size_t n = 0; n < filled.size(); ++n) {
            Eigen::Vector4d& sum = sums[b][n];
            sum += (sum.dot(filled[n].coeffs()) < 0 ? -weight : weight) * filled[n].coeffs();
        }
    });
    for (std::size_t b = 0; b < target.bones.size(); ++b) {
        for (std::size_t t = bad.begin; t < bad.end; ++t) {
            to.rotations[to.index(t, target.bones[b])] = fromEigen(Quaterniond(Eigen::Vector4d(sums[b][t - bad.begin].normalized())));
        }
    }
}

}  // namespace

double angleBetween(const Rotation& a, const Rotation& b) {
    return toVector(toEigen(a).conjugate() * toEigen(b)).norm() * 180 / std::numbers::pi;
}

BoneMotion inWorld(const BoneMotion& motion) {
    BoneMotion world = motion;
    for (std::size_t t = 0; t < motion.frames; ++t) {
        for (std::size_t b = 0; b < motion.bones.size(); ++b) {
            if (motion.bones[b].parent < 0) continue;
            const std::size_t i = motion.index(t, b), above = motion.index(t, static_cast<std::size_t>(motion.bones[b].parent));
            const Quaterniond turn = toEigen(world.rotations[above]);
            world.positions[i] = fromEigen(Vector3d(toEigen(world.positions[above]) + turn * toEigen(motion.positions[i])));
            world.rotations[i] = fromEigen((turn * toEigen(motion.rotations[i])).normalized());
        }
    }
    return world;
}

BoneMotion repairBones(const BoneMotion& motion, const BoneRepair& repair, RepairMethod method, const Progress& progress) {
    if (repair.bones.empty()) throw std::invalid_argument("choose at least one bone to repair");
    if (repair.begin >= repair.end || repair.end > motion.frames) {
        throw std::invalid_argument("the frames to repair are not in the recording, which has " + std::to_string(motion.frames));
    }
    if (repair.begin == 0 && repair.end == motion.frames) {
        throw std::invalid_argument("the repair covers the whole recording, which leaves nothing to work from");
    }
    for (const std::size_t b : repair.bones) {
        if (b >= motion.bones.size()) throw std::invalid_argument("there is no bone " + std::to_string(b));
    }
    BoneRepair once = repair;
    std::sort(once.bones.begin(), once.bones.end());
    once.bones.erase(std::unique(once.bones.begin(), once.bones.end()), once.bones.end());
    BoneMotion result = motion;
    interpolate(motion, once, method == RepairMethod::slerp ? 0 : 1, result);
    // Bones this cannot handle, such as roots, stay as interpolated.
    if (method == RepairMethod::learned) learnFromOthers(motion, once, progress, result);
    return result;
}

}  // namespace datafill
