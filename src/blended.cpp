#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <vector>

#include "alignment.hpp"
#include "datafill/baselines.hpp"

namespace datafill {
namespace {

constexpr double kUnknown = std::numeric_limits<double>::infinity();
constexpr double kNoiseMm = 0.1;

/// Passes on how far part of the job has got, and stops the job if it is cancelled.
class Stage {
public:
    Stage(const Progress& progress, double from, double to) : progress_(progress), from_(from), to_(to) {}
    void operator()(double done) const {
        if (progress_ && !progress_(std::lerp(from_, to_, done))) throw Cancelled();
    }

private:
    const Progress& progress_;
    double from_, to_;
};

/// The gaps to fill, by marker.
using GapLists = std::vector<std::vector<Gap>>;

using Points = Eigen::Matrix<double, 3, Eigen::Dynamic>;  ///< One column per marker.

/// A fill, and how far off each filled point is expected to be (root mean square, mm).
struct Estimate {
    Sequence fill;
    std::vector<double> error;  ///< frames * markers; kUnknown where there is no estimate.
};

/// Position and orientation of the whole body in one frame.
struct Body {
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();  ///< World to body.
    bool known = false;                                      ///< Enough markers were visible.
};

/// Fits the body in each frame to its average pose. Markers count by how well they keep
/// their place in it, so the trunk decides. Counting them all the same lets swinging arms
/// turn the whole body, or leave the way it faces so uncertain that it spins round.
/// Interpolated markers count for little.
class BodyFit {
public:
    BodyFit(const Sequence& input, const Sequence& linear, const std::vector<std::size_t>& markers, const Stage& stage)
        : input_(input), linear_(linear), markers_(markers), bodies_(input.frames()),
          steadiness_(Eigen::VectorXd::Ones(static_cast<Eigen::Index>(markers.size()))) {
        if (markers.empty()) return;
        const auto count = static_cast<Eigen::Index>(markers.size());
        Points pose;
        for (int pass = 0; pass < 3; ++pass) {  // First pass: take frame 0 as the average pose.
            Points sum = Points::Zero(3, count);
            Eigen::VectorXd squares = Eigen::VectorXd::Zero(count);
            const std::size_t frames = pass == 0 ? 1 : input.frames();
            for (std::size_t t = 0; t < frames; ++t) {
                if (t % 256 == 0) stage((pass + static_cast<double>(t) / static_cast<double>(frames)) / 3);
                bodies_[t] = fit(t, t, pose);
                const Points turned = bodies_[t].rotation * pose;
                sum += turned;
                squares += turned.colwise().squaredNorm().transpose();
            }
            reference_ = sum / static_cast<double>(frames);
            if (pass > 0) {
                const Eigen::VectorXd variance =
                    squares / static_cast<double>(frames) - reference_.colwise().squaredNorm().transpose();
                steadiness_ = (variance.array().max(0) + kSteadyMm * kSteadyMm).inverse();
                steadiness_ /= steadiness_.maxCoeff();
            }
            // Keep the weighted centre of the reference meaningful for the next pass.
            reference_.colwise() -= Eigen::Vector3d(reference_ * steadiness_ / steadiness_.sum());
        }
    }

    const Body& at(std::size_t t) const { return bodies_[t]; }

    /// The body at `t`, trusting only markers that are also visible at `other`. A marker that
    /// appears or vanishes shifts the fit, which would look like movement between the two.
    Body shared(std::size_t t, std::size_t other) const {
        for (const std::size_t m : markers_) {
            if (input_.valid(t, m) == input_.valid(other, m)) continue;
            Points pose;
            return fit(t, other, pose);
        }
        return bodies_[t];
    }

private:
    const Sequence& input_;
    const Sequence& linear_;
    const std::vector<std::size_t>& markers_;
    static constexpr double kSteadyMm = 20;  ///< Keeps one marker from deciding alone.
    std::vector<Body> bodies_;
    Eigen::VectorXd steadiness_;  ///< Weight of each marker, at most 1.
    Points reference_;  ///< Empty during the first pass.

    /// Leaves `pose` holding the markers relative to the body's centre.
    Body fit(std::size_t t, std::size_t other, Points& pose) const {
        constexpr double kInterpolatedWeight = 0.02;
        constexpr std::size_t kMinVisible = 4;
        const auto count = static_cast<Eigen::Index>(markers_.size());
        pose.resize(3, count);
        Eigen::VectorXd weights(count);
        std::size_t visible = 0;
        for (Eigen::Index i = 0; i < count; ++i) {
            const std::size_t m = markers_[static_cast<std::size_t>(i)];
            const bool valid = input_.valid(t, m) && input_.valid(other, m);
            pose.col(i) = toEigen(linear_.point(t, m));
            weights[i] = steadiness_[i] * (valid ? 1 : kInterpolatedWeight);
            visible += valid;
        }
        Body body;
        body.known = visible >= kMinVisible;
        body.centre = pose * weights / weights.sum();
        pose.colwise() -= body.centre;
        if (reference_.size() > 0) body.rotation = bestRotation(pose * weights.asDiagonal() * reference_.transpose(), 1e-3);
        return body;
    }
};

struct Helper {
    std::size_t marker;
    double variation;  ///< Standard deviation of its distance to the missing marker, mm.
};

/// Predicts one marker from a fixed set of helpers, learned from frames that show them all.
struct Predictor {
    std::vector<Helper> helpers;
    Eigen::VectorXd weights;
    Points reference;          ///< Average helper positions, in the body's frame.
    Eigen::Vector3d mean;      ///< Average marker position, in the helpers' frame.
    Eigen::VectorXd helperMean;
    Eigen::MatrixXd slope;     ///< 3 by 3 * helpers. Empty if the average alone predicts better.
    double error = kUnknown;
    double keeps = 0.9;        ///< Share of the miss still there one frame later.
};

/// Moves points from the body's frame to one that follows the helpers.
struct Local {
    Eigen::Vector3d from = Eigen::Vector3d::Zero(), to = Eigen::Vector3d::Zero();
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();

    Eigen::Vector3d apply(const Eigen::Vector3d& p) const { return rotation * (p - from) + to; }
    Eigen::Vector3d undo(const Eigen::Vector3d& p) const { return rotation.transpose() * (p - to) + from; }
};

class NeighbourModel {
public:
    NeighbourModel(const Sequence& input, const Stage& stage)
        : input_(input), linear_(LinearFiller().fill(input)), markers_(measuredMarkers()),
          bodies_(input, linear_, markers_, stage) {}

    Estimate fill(const GapLists& wanted, const Stage& stage) const {
        Estimate result{Sequence(input_.frames(), input_.markers(), input_.frameRate()),
                        std::vector<double>(input_.frames() * input_.markers(), kUnknown)};
        double total = 0, done = 0;
        for (const std::size_t m : markers_) total += static_cast<double>(wanted[m].size());
        for (const std::size_t m : markers_) {
            const std::vector<Gap>& gaps = wanted[m];
            if (gaps.empty()) continue;
            const std::vector<Helper> helpers = findHelpers(m);
            std::map<std::vector<std::size_t>, Predictor> learned;  // By helpers, as places in the list.
            // The best helpers visible in both frames.
            const auto predictorFor = [&](std::size_t t, std::size_t other) -> const Predictor& {
                std::vector<std::size_t> visible;
                for (std::size_t i = 0; i < helpers.size() && visible.size() < kMaxHelpers; ++i) {
                    if (input_.valid(t, helpers[i].marker) && input_.valid(other, helpers[i].marker)) visible.push_back(i);
                }
                const auto found = learned.find(visible);
                if (found != learned.end()) return found->second;
                stage(done / total);  // Learning takes nearly all the time.
                return learned.emplace(visible, learn(m, helpers, visible)).first->second;
            };
            const double wander = wanderOf(m), reach = reachOf(m);
            for (const Gap& gap : gaps) {
                fillGap(m, gap, predictorFor, wander, reach, result);
                stage(++done / total);
            }
        }
        return result;
    }

private:
    static constexpr std::size_t kMaxHelpers = 6;
    static constexpr std::size_t kMinExamples = 12;
    static constexpr std::size_t kMaxExamples = 160;
    static constexpr double kMaxLag = 24;  ///< Frames apart at which two misses still say how quickly it changes.

    const Sequence& input_;
    Sequence linear_;
    std::vector<std::size_t> markers_;  ///< Those measured at least once.
    BodyFit bodies_;

    std::vector<std::size_t> measuredMarkers() const {
        std::vector<std::size_t> markers;
        for (std::size_t m = 0; m < input_.markers(); ++m) {
            if (linear_.valid(0, m)) markers.push_back(m);
        }
        return markers;
    }

    Eigen::Vector3d inBody(const Body& body, std::size_t t, std::size_t m) const {
        return body.rotation * (toEigen(linear_.point(t, m)) - body.centre);  // As measured, where it was.
    }

    /// How far a marker can plausibly move in one frame, from the most it did while measured.
    double reachOf(std::size_t m) const {
        double most = 0;
        std::size_t count = 0;
        for (std::size_t t = 1; t < input_.frames(); ++t) {
            if (!input_.valid(t - 1, m) || !input_.valid(t, m)) continue;
            most = std::max<double>(most, length(input_.point(t, m) - input_.point(t - 1, m)));
            ++count;
        }
        return count >= 30 ? 1.5 * most + 1 : kUnknown;
    }

    /// Mean squared distance a marker moves, per frame, when all that is known is where it was.
    double wanderOf(std::size_t m) const {
        constexpr std::size_t kLag = 16;
        double sum = 0, count = 0;
        for (std::size_t t = 0; t + kLag < input_.frames(); t += 3) {
            if (!input_.valid(t, m) || !input_.valid(t + kLag, m)) continue;
            const double d = length(input_.point(t + kLag, m) - input_.point(t, m));
            sum += d * d;
            ++count;
        }
        return count > 0 ? sum / (count * kLag) + kNoiseMm * kNoiseMm : 1000;
    }

    /// Markers whose distance to `marker` varies least, best first.
    std::vector<Helper> findHelpers(std::size_t marker) const {
        const std::size_t stride = std::max<std::size_t>(1, input_.frames() / 500);
        std::vector<Helper> helpers;
        for (const std::size_t k : markers_) {
            if (k == marker) continue;
            double count = 0, mean = 0, squares = 0;
            for (std::size_t t = 0; t < input_.frames(); t += stride) {
                if (!input_.valid(t, marker) || !input_.valid(t, k)) continue;
                const double distance = length(input_.point(t, marker) - input_.point(t, k)), delta = distance - mean;
                mean += delta / ++count;
                squares += delta * (distance - mean);
            }
            if (count >= static_cast<double>(kMinExamples)) helpers.push_back({k, std::sqrt(squares / count)});
        }
        std::sort(helpers.begin(), helpers.end(), [](const Helper& a, const Helper& b) { return a.variation < b.variation; });
        return helpers;
    }

    Points helperPoints(const Predictor& p, const Body& body, std::size_t t) const {
        Points points(3, static_cast<Eigen::Index>(p.helpers.size()));
        for (std::size_t i = 0; i < p.helpers.size(); ++i) points.col(static_cast<Eigen::Index>(i)) = inBody(body, t, p.helpers[i].marker);
        return points;
    }

    static Local align(const Predictor& p, const Points& points) {
        Local local;
        if (p.helpers.empty()) return local;  // Stay in the body's frame.
        local.from = points * p.weights;
        local.to = p.reference * p.weights;
        double uncertainty = 0;
        for (Eigen::Index i = 0; i < p.weights.size(); ++i) {
            const double v = p.helpers[static_cast<std::size_t>(i)].variation;
            uncertainty += p.weights[i] * (v * v + kNoiseMm * kNoiseMm);
        }
        local.rotation = bestRotation((points.colwise() - local.from) * p.weights.asDiagonal() *
                                          (p.reference.colwise() - local.to).transpose(), uncertainty);
        return local;
    }

    Predictor learn(std::size_t marker, const std::vector<Helper>& all, const std::vector<std::size_t>& visible) const {
        Predictor p;
        for (const std::size_t i : visible) p.helpers.push_back(all[i]);
        std::vector<std::size_t> examples;
        for (;; p.helpers.pop_back()) {  // Drop the least rigid helper until there is enough to learn from.
            examples.clear();
            for (std::size_t t = 0; t < input_.frames(); ++t) {
                if (input_.valid(t, marker) && (bodies_.at(t).known || !p.helpers.empty()) &&
                    std::all_of(p.helpers.begin(), p.helpers.end(), [&](const Helper& h) { return input_.valid(t, h.marker); })) {
                    examples.push_back(t);
                }
            }
            if (examples.size() >= kMinExamples || p.helpers.empty()) break;
        }
        if (examples.empty()) return p;
        const std::vector<std::size_t> every = examples;
        if (every.size() > kMaxExamples) {
            examples.resize(kMaxExamples);
            for (std::size_t i = 0; i < kMaxExamples; ++i) examples[i] = every[i * every.size() / kMaxExamples];
        }

        const auto helperCount = static_cast<Eigen::Index>(p.helpers.size());
        const auto rows = static_cast<Eigen::Index>(examples.size());
        p.weights.resize(helperCount);
        for (Eigen::Index i = 0; i < helperCount; ++i) {
            const double v = p.helpers[static_cast<std::size_t>(i)].variation;
            p.weights[i] = 1 / (v * v + 1);  // The 1 mm floor stops one helper taking all the weight.
        }
        if (helperCount > 0) p.weights /= p.weights.sum();

        std::vector<Points> points;
        for (const std::size_t t : examples) points.push_back(helperPoints(p, bodies_.at(t), t));
        p.reference = Points::Zero(3, helperCount);
        if (helperCount > 0) {
            p.reference = points[points.size() / 2];
            for (int pass = 0; pass < 2; ++pass) {
                Points sum = Points::Zero(3, helperCount);
                for (const Points& q : points) {
                    const Local local = align(p, q);
                    sum += (local.rotation * (q.colwise() - local.from)).colwise() + local.to;
                }
                p.reference = sum / static_cast<double>(points.size());
            }
        }

        // Rows of y: the marker, following the helpers. Rows of x: what is left of the helpers' own movement.
        Eigen::MatrixXd x(rows, helperCount * 3), y(rows, 3);
        const auto describe = [&](std::size_t t, const Points& q, auto&& helpersRow, auto&& markerRow) {
            const Local local = align(p, q);
            markerRow = local.apply(inBody(bodies_.at(t), t, marker)).transpose();
            const Points moved = (local.rotation * (q.colwise() - local.from)).colwise() + local.to;
            helpersRow = moved.reshaped().transpose();
        };
        for (Eigen::Index r = 0; r < rows; ++r) {
            const auto i = static_cast<std::size_t>(r);
            describe(examples[i], points[i], x.row(r), y.row(r));
        }
        // Learn from one half of the recording and test on the other, both ways round. This
        // gives an honest error, and shows whether the slope is worth using at all.
        double plain = 0, sloped = 0;
        const Eigen::Index half = rows / 2;
        if (half > 0) {
            for (const bool swap : {false, true}) {
                const Eigen::Index learnFrom = swap ? half : 0, learnCount = swap ? rows - half : half;
                const Eigen::Index testFrom = swap ? 0 : half, testCount = rows - learnCount;
                const auto xl = x.middleRows(learnFrom, learnCount), yl = y.middleRows(learnFrom, learnCount);
                const auto xt = x.middleRows(testFrom, testCount), yt = y.middleRows(testFrom, testCount);
                const Eigen::MatrixXd off = yt.rowwise() - yl.colwise().mean();
                plain += off.squaredNorm();
                if (helperCount > 0) {
                    sloped += (off - (xt.rowwise() - xl.colwise().mean()) * fitSlope(xl, yl).transpose()).squaredNorm();
                }
            }
        }
        p.mean = y.colwise().mean().transpose();
        p.helperMean = x.colwise().mean().transpose();
        if (helperCount > 0 && sloped < plain) p.slope = fitSlope(x, y);
        const double squares = helperCount > 0 ? std::min(plain, sloped) : plain;
        // How quickly the miss changes tells how far a measured point can be trusted to correct it.
        const auto missesOf = [&](const Eigen::MatrixXd& helpersRows, const Eigen::MatrixXd& markerRows) -> Eigen::MatrixXd {
            const Eigen::MatrixXd misses = markerRows.rowwise() - p.mean.transpose();
            if (p.slope.size() == 0) return misses;
            return misses - (helpersRows.rowwise() - p.helperMean.transpose()) * p.slope.transpose();
        };
        const Eigen::MatrixXd misses = missesOf(x, y);
        if (rows >= static_cast<Eigen::Index>(kMinExamples)) p.error = std::hypot(std::sqrt(squares / static_cast<double>(rows)), kNoiseMm);
        double change = 0, lags = 0, count = 0;
        for (Eigen::Index r = 1; r < rows; ++r) {
            const auto lag = static_cast<double>(examples[static_cast<std::size_t>(r)] - examples[static_cast<std::size_t>(r - 1)]);
            if (lag > kMaxLag) continue;
            change += (misses.row(r) - misses.row(r - 1)).squaredNorm();
            lags += lag;
            ++count;
        }
        if (count < static_cast<double>(kMinExamples) && every.size() > examples.size()) {
            // In a long recording the examples are too far apart to tell, so give each a partner nearby.
            constexpr std::size_t kPartnerLag = 8;
            change = lags = count = 0;
            Eigen::MatrixXd px(1, helperCount * 3), py(1, 3);
            for (Eigen::Index r = 0; r < rows; ++r) {
                const std::size_t t = examples[static_cast<std::size_t>(r)];
                const auto next = std::lower_bound(every.begin(), every.end(), t + kPartnerLag);
                if (next == every.end() || static_cast<double>(*next - t) > kMaxLag) continue;
                describe(*next, helperPoints(p, bodies_.at(*next), *next), px.row(0), py.row(0));
                change += (missesOf(px, py) - misses.row(r)).squaredNorm();
                lags += static_cast<double>(*next - t);
                ++count;
            }
        }
        if (count > 0 && std::isfinite(p.error)) {
            const double kept = 1 - change / count / (2 * p.error * p.error);
            p.keeps = std::clamp(std::pow(std::max(kept, 1e-6), count / lags), 0.5, 0.9999);
        }
        return p;
    }

    static Eigen::MatrixXd fitSlope(const Eigen::MatrixXd& x, const Eigen::MatrixXd& y) {
        constexpr double kRidgeMm2 = 1;
        const Eigen::MatrixXd a = x.rowwise() - x.colwise().mean(), b = y.rowwise() - y.colwise().mean();
        const Eigen::MatrixXd square =
            a.transpose() * a + kRidgeMm2 * static_cast<double>(x.rows()) * Eigen::MatrixXd::Identity(x.cols(), x.cols());
        return square.llt().solve(a.transpose() * b).transpose();
    }

    /// Where the marker should be, and how the frame that follows its helpers is turned.
    struct Prediction {
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        Eigen::Matrix3d toWorld = Eigen::Matrix3d::Identity();
    };

    Prediction predict(const Predictor& p, const Body& body, std::size_t t) const {
        const Points points = helperPoints(p, body, t);
        const Local local = align(p, points);
        Eigen::Vector3d value = p.mean;
        if (p.slope.size() > 0) {
            const Points moved = (local.rotation * (points.colwise() - local.from)).colwise() + local.to;
            value += p.slope * (moved.reshaped() - p.helperMean);
        }
        return {body.rotation.transpose() * local.undo(value) + body.centre, (local.rotation * body.rotation).transpose()};
    }

    /// How the marker gets from one frame to the next: it moves as predicted, keeping most of
    /// the last frame's miss, plus something unknown.
    struct Step {
        Prediction from, to;
        double keeps = 1;
        double variance = 0;  ///< mm^2
    };

    /// A position with its uncertainty.
    struct Belief {
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        double variance = kUnknown;
    };

    /// Walks through the gap from the measured point on each side, and combines the two by how
    /// certain they are. Each step uses only helpers visible in both of its frames, so one
    /// that appears or vanishes changes how certain the fill is but never makes it jump.
    template <typename PredictorFor>
    void fillGap(std::size_t m, const Gap& gap, const PredictorFor& predictorFor, double wander, double reach,
                 Estimate& result) const {
        const std::size_t count = gap.end - gap.begin;
        const auto usable = [](const Predictor& p, const Body& body) {
            return std::isfinite(p.error) && (body.known || !p.helpers.empty());
        };
        const auto alone = [&](std::size_t t) -> Belief {  // Without knowing where it was.
            const Predictor& p = predictorFor(t, t);
            if (!usable(p, bodies_.at(t))) return {};
            return {predict(p, bodies_.at(t), t).position, p.error * p.error};
        };
        // The best helpers visible on both sides of the dropout around the step to `t`, or on
        // the one side there is.
        std::size_t dropoutBegin = 0, dropoutEnd = 0;  // Last frame before and first one after.
        const auto acrossDropout = [&](std::size_t t) -> const Predictor& {
            const auto seen = [&](std::size_t f) { return usable(predictorFor(f, f), bodies_.at(f)); };
            if (t <= dropoutBegin || t > dropoutEnd) {
                dropoutBegin = t - 1;
                dropoutEnd = t;
                while (dropoutBegin > 0 && !seen(dropoutBegin)) --dropoutBegin;
                while (dropoutEnd + 1 < input_.frames() && !seen(dropoutEnd)) ++dropoutEnd;
                if (!seen(dropoutBegin)) dropoutBegin = dropoutEnd;
                if (!seen(dropoutEnd)) dropoutEnd = dropoutBegin;
            }
            return predictorFor(dropoutBegin, dropoutEnd);
        };
        const auto stepTo = [&](std::size_t t) -> Step {
            const Body from = bodies_.shared(t - 1, t), to = bodies_.shared(t, t - 1);
            // Helpers almost in a line leave their twist around it undetermined, and the fitted
            // rotation can flip between frames. The marker did not really move that far.
            // Move it with the whole body instead, but no less certainly than usual: the solution
            // would put all of the disagreement between the two sides into an uncertain step.
            const Prediction bodyFrom{from.centre, from.rotation.transpose()}, bodyTo{to.centre, to.rotation.transpose()};
            const auto orBody = [&](const Step& s) -> Step {
                if ((s.to.position - s.from.position).norm() <= reach) return s;
                return {bodyFrom, bodyTo, 1, s.variance};
            };
            const Predictor& p = predictorFor(t - 1, t);
            if (usable(p, from) && usable(p, to)) {
                return orBody({predict(p, from, t - 1), predict(p, to, t), p.keeps, p.error * p.error * (1 - p.keeps * p.keeps)});
            }
            // Too few markers are visible. Follow the helpers as interpolated across the dropout:
            // standing still would stop the marker dead for a moment.
            const Predictor& blind = acrossDropout(t);
            if (!usable(blind, from) || !usable(blind, to)) return {bodyFrom, bodyTo, 1, wander};
            // Interpolated helpers are nearly exact over a few frames, and little use over many.
            const double part = dropoutEnd > dropoutBegin ? static_cast<double>(dropoutEnd - dropoutBegin) / 32 : 1;
            return orBody({predict(blind, from, t - 1), predict(blind, to, t), 1, wander * std::min(1.0, part * part)});
        };

        std::vector<Belief> forward(count);
        std::vector<Step> steps(count + 1);  // steps[i] leads to frame gap.begin + i.
        Belief now;
        if (gap.begin > 0) now = {toEigen(input_.point(gap.begin - 1, m)), 0};
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t t = gap.begin + i;
            if (t > 0) steps[i] = stepTo(t);
            if (std::isfinite(now.variance)) {
                const Step& s = steps[i];
                now.mean = s.to.position + s.keeps * (s.to.toWorld * (s.from.toWorld.transpose() * (now.mean - s.from.position)));
                now.variance = s.keeps * s.keeps * now.variance + s.variance;
            } else {
                now = alone(t);
            }
            forward[i] = now;
        }
        now = {};
        if (gap.end < input_.frames()) {
            now = {toEigen(input_.point(gap.end, m)), 0};
            steps[count] = stepTo(gap.end);
        }
        for (std::size_t i = count; i-- > 0;) {
            if (std::isfinite(now.variance)) {
                const Step& s = steps[i + 1];
                now.mean = s.from.position + s.from.toWorld * (s.to.toWorld.transpose() * (now.mean - s.to.position)) / s.keeps;
                now.variance = (now.variance + s.variance) / (s.keeps * s.keeps);
            }
            const double a = 1 / forward[i].variance, b = 1 / now.variance;  // 0 where nothing is known.
            if (a + b <= 0) continue;
            result.fill.setPoint(gap.begin + i, m, fromEigen((a * forward[i].mean + b * now.mean) / (a + b)));
            result.error[(gap.begin + i) * input_.markers() + m] = std::hypot(std::sqrt(1 / (a + b)), kNoiseMm);
        }
    }
};

/// How far off linear and cubic interpolation are on this recording, by gap length and
/// place in the gap, found by hiding measured points and filling them.
///
/// Errors are kept relative to how sharply each marker accelerates, so that all markers
/// can share the few long measured stretches there are.
class InterpolationErrors {
public:
    InterpolationErrors(const Sequence& input, const GapLists& wanted, const Stage& stage) : input_(input) {
        for (std::size_t m = 0; m < input.markers(); ++m) sharpness_.push_back(sharpness(m));
        std::size_t longest = 0;
        for (std::size_t m = 0; m < input.markers(); ++m) {
            for (const Gap& gap : wanted[m]) {
                if (gap.begin > 0 && gap.end < input.frames()) longest = std::max(longest, gap.end - gap.begin);
            }
        }
        for (std::size_t span = 1; longest > 0; span *= 2) {
            Profile profile;
            profile.span = span;
            if (!measure(profile)) break;
            profiles_.push_back(profile);
            stage(std::min(1.0, std::log2(static_cast<double>(span) * 2) / std::log2(static_cast<double>(longest) * 4)));
            if (span >= longest) break;
        }
    }

    /// {linear, cubic} for a frame inside a gap that has measured points on both sides.
    std::array<double, 2> inside(std::size_t marker, const Gap& gap, std::size_t t) const {
        if (profiles_.empty()) return {kUnknown, kUnknown};
        const std::size_t span = gap.end - gap.begin;
        // Between bins, interpolate: a step in the weights would be a jump in the fill.
        const std::size_t edge = std::min(t - gap.begin, gap.end - 1 - t), half = (span + 1) / 2;
        const std::size_t bin = binOf(t - gap.begin, span);
        std::size_t below = bin, above = bin;
        double part = 0;
        if (half > kBins) {
            const double place = std::clamp(static_cast<double>(edge * kBins) / static_cast<double>(half) - 0.5, 0.0, kBins - 1.0);
            below = static_cast<std::size_t>(place);
            above = std::min(below + 1, kBins - 1);
            part = place - static_cast<double>(below);
        }
        std::size_t i = 0;
        while (i + 1 < profiles_.size() && profiles_[i].span < span) ++i;
        const Profile &high = profiles_[i], &low = profiles_[i > 0 ? i - 1 : 0];
        std::array<double, 2> errors{};
        for (std::size_t k = 0; k < 2; ++k) {
            // Interpolate between measured lengths, or extend the trend beyond the longest.
            const double a = std::lerp(low.error[k][below], low.error[k][above], part);
            const double b = std::lerp(high.error[k][below], high.error[k][above], part);
            double value = b;
            if (i > 0) {
                const double x = std::log2(static_cast<double>(span) / static_cast<double>(low.span));
                value = a * std::pow(std::max(1.0, b / a), x);
            }
            errors[k] = value * sharpness_[marker];
        }
        return errors;
    }

    /// Error of repeating a measured position `distance` frames away.
    double holding(std::size_t marker, std::size_t distance) const {
        std::size_t low = 1;
        while (low * 2 <= distance) low *= 2;
        const double a = heldFor(marker, low), b = heldFor(marker, low * 2);
        if (!std::isfinite(a) || !std::isfinite(b)) return a;
        return std::lerp(a, b, static_cast<double>(distance - low) / static_cast<double>(low));
    }

private:
    double heldFor(std::size_t marker, std::size_t distance) const {
        double sum = 0, count = 0;
        const std::size_t stride = std::max<std::size_t>(1, input_.frames() / 200);
        for (std::size_t t = 0; t + distance < input_.frames(); t += stride) {
            if (!input_.valid(t, marker) || !input_.valid(t + distance, marker)) continue;
            const double d = length(input_.point(t + distance, marker) - input_.point(t, marker));
            sum += d * d;
            ++count;
        }
        return count > 0 ? std::hypot(std::sqrt(sum / count), kNoiseMm) : kUnknown;
    }

    static constexpr std::size_t kBins = 6;
    struct Profile {
        std::size_t span = 0;
        std::array<std::array<double, kBins>, 2> error{};
    };

    const Sequence& input_;
    std::vector<double> sharpness_;
    std::vector<Profile> profiles_;  ///< Spans 1, 2, 4, ...

    /// Nearness to the closer end, so both halves of a gap share their samples.
    static std::size_t binOf(std::size_t offset, std::size_t span) {
        const std::size_t edge = std::min(offset, span - 1 - offset), half = (span + 1) / 2;
        return std::min(kBins - 1, edge * kBins / half);
    }

    double sharpness(std::size_t m) const {
        constexpr std::size_t kStep = 8;
        double sum = 0, count = 0;
        for (std::size_t t = kStep; t + kStep < input_.frames(); t += 3) {
            if (!input_.valid(t - kStep, m) || !input_.valid(t, m) || !input_.valid(t + kStep, m)) continue;
            const double d = length(input_.point(t - kStep, m) + input_.point(t + kStep, m) - input_.point(t, m) * 2);
            sum += d * d;
            ++count;
        }
        return count > 0 ? std::hypot(std::sqrt(sum / count), 0.5) : 1;
    }

    bool measure(Profile& profile) const {
        const std::size_t span = profile.span, frames = input_.frames();
        std::array<std::array<double, kBins>, 2> sums{};
        std::array<double, kBins> counts{};
        if (frames < span + 4) return false;
        for (std::size_t round = 0; round < 2; ++round) {
            Sequence hidden = input_;
            std::vector<std::optional<Gap>> spans(input_.markers());
            for (std::size_t m = 0; m < input_.markers(); ++m) {
                // A different starting place for each marker and round, then the first stretch that fits.
                const std::size_t places = frames - span - 3;
                const std::size_t offset = (m * 7919 + round * 104729) % places;
                std::size_t run = 0;
                for (std::size_t i = 0; i < frames + span + 4 && !spans[m]; ++i) {
                    const std::size_t t = (offset + i) % frames;
                    run = t == 0 ? 0 : run;  // A stretch cannot wrap past the end.
                    run = input_.valid(t, m) ? run + 1 : 0;
                    if (run == span + 4) spans[m] = Gap{t - span - 1, t - 1};
                }
                if (!spans[m]) continue;
                for (std::size_t t = spans[m]->begin; t < spans[m]->end; ++t) hidden.setMissing(t, m);
            }
            const std::array<Sequence, 2> fills{LinearFiller().fill(hidden), CubicFiller().fill(hidden)};
            const std::size_t stride = std::max<std::size_t>(1, span / 24);
            for (std::size_t m = 0; m < input_.markers(); ++m) {
                if (!spans[m]) continue;
                for (std::size_t t = spans[m]->begin; t < spans[m]->end; t += stride) {
                    const std::size_t bin = binOf(t - spans[m]->begin, span);
                    ++counts[bin];
                    for (std::size_t k = 0; k < 2; ++k) {
                        const double e = length(fills[k].point(t, m) - input_.point(t, m)) / sharpness_[m];
                        sums[k][bin] += e * e;
                    }
                }
            }
        }
        // Short spans do not reach every bin; borrow from the next one towards the edge.
        if (counts[0] == 0) return false;
        for (std::size_t bin = 0; bin < kBins; ++bin) {
            for (std::size_t k = 0; k < 2; ++k) {
                profile.error[k][bin] = counts[bin] > 0 ? std::sqrt(sums[k][bin] / counts[bin]) + 1e-6 : profile.error[k][bin - 1];
            }
        }
        return true;
    }
};

}  // namespace

namespace {

GapLists allGaps(const Sequence& input) {
    GapLists gaps;
    for (std::size_t m = 0; m < input.markers(); ++m) gaps.push_back(findGaps(input, m));
    return gaps;
}

}  // namespace

void NeighbourFiller::predict(const Sequence& input, Sequence& output) const {
    output = LinearFiller().fill(input);
    if (input.frames() == 0) return;
    const Progress none;
    const Stage stage(none, 0, 1);
    const Estimate estimate = NeighbourModel(input, stage).fill(allGaps(input), stage);
    for (std::size_t t = 0; t < input.frames(); ++t) {
        for (std::size_t m = 0; m < input.markers(); ++m) {
            if (estimate.fill.valid(t, m)) output.setPoint(t, m, estimate.fill.point(t, m));
        }
    }
}

void BlendedFiller::predict(const Sequence& input, Sequence& output) const {
    const Sequence linear = LinearFiller().fill(input), cubic = CubicFiller().fill(input);
    GapLists wanted(input.markers());
    if (config_.only.empty()) wanted = allGaps(input);
    for (const FilledGap& gap : config_.only) wanted.at(gap.marker).push_back({gap.begin, gap.end});
    const Estimate neighbour =
        NeighbourModel(input, Stage(config_.progress, 0, 0.1)).fill(wanted, Stage(config_.progress, 0.1, 0.8));
    const InterpolationErrors errors(input, wanted, Stage(config_.progress, 0.8, 1));
    for (std::size_t m = 0; m < input.markers(); ++m) {
        if (!linear.valid(0, m)) continue;  // Never measured.
        for (const Gap& gap : wanted[m]) {
            const bool inside = gap.begin > 0 && gap.end < input.frames();
            for (std::size_t t = gap.begin; t < gap.end; ++t) {
                std::array<double, 2> interpolation{kUnknown, kUnknown};
                if (inside) interpolation = errors.inside(m, gap, t);
                else interpolation[0] = errors.holding(m, gap.begin == 0 ? gap.end - t : t + 1 - gap.begin);

                Eigen::Vector3d sum = Eigen::Vector3d::Zero();
                double total = 0;
                const auto add = [&](const Sequence& fill, double error) {
                    if (!std::isfinite(error)) return;
                    // The fourth power leans towards the best method more than independent errors would call for.
                    const double weight = std::pow(std::max(error, 1e-3), -4);
                    sum += weight * toEigen(fill.point(t, m));
                    total += weight;
                };
                add(linear, interpolation[0]);
                add(cubic, interpolation[1]);
                add(neighbour.fill, neighbour.error[t * input.markers() + m]);
                output.setPoint(t, m, total > 0 ? fromEigen(sum / total) : linear.point(t, m));
            }
        }
    }
}

}  // namespace datafill
