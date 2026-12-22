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

/// Fits every frame to the average pose. Interpolated markers count for little.
std::vector<Body> fitBodies(const Sequence& input, const Sequence& linear, const std::vector<std::size_t>& markers) {
    constexpr double kInterpolatedWeight = 0.02;
    constexpr std::size_t kMinVisible = 4;
    const auto count = static_cast<Eigen::Index>(markers.size());
    std::vector<Body> bodies(input.frames());
    Points pose(3, count), reference = Points::Zero(3, count);
    Eigen::VectorXd weights(count);
    for (int pass = 0; pass < 3; ++pass) {  // First pass: take frame 0 as the average pose.
        Points sum = Points::Zero(3, count);
        const std::size_t frames = pass == 0 ? 1 : input.frames();
        for (std::size_t t = 0; t < frames; ++t) {
            std::size_t visible = 0;
            for (Eigen::Index i = 0; i < count; ++i) {
                const std::size_t m = markers[static_cast<std::size_t>(i)];
                pose.col(i) = toEigen(linear.point(t, m));
                weights[i] = input.valid(t, m) ? 1 : kInterpolatedWeight;
                visible += input.valid(t, m);
            }
            Body& body = bodies[t];
            body.known = visible >= kMinVisible;
            body.centre = pose * weights / weights.sum();
            pose.colwise() -= body.centre;
            if (pass > 0) body.rotation = bestRotation(pose * weights.asDiagonal() * reference.transpose(), 1);
            sum += body.rotation * pose;
        }
        reference = sum / static_cast<double>(frames);
        // Keep the weighted centre of the reference meaningful for the next pass.
        reference.colwise() -= Eigen::Vector3d(reference.rowwise().mean());
    }
    return bodies;
}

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
    double drift = kUnknown;   ///< How fast the error changes, mm per frame.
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
    explicit NeighbourModel(const Sequence& input)
        : input_(input), linear_(LinearFiller().fill(input)), markers_(measuredMarkers()),
          bodies_(fitBodies(input, linear_, markers_)) {}

    Estimate fill() const {
        Estimate result{Sequence(input_.frames(), input_.markers(), input_.frameRate()),
                        std::vector<double>(input_.frames() * input_.markers(), kUnknown)};
        for (const std::size_t m : markers_) {
            const std::vector<Gap> gaps = findGaps(input_, m);
            if (gaps.empty()) continue;
            const std::vector<Helper> helpers = findHelpers(m);
            std::map<std::vector<std::size_t>, Predictor> learned;  // By helpers, as places in the list.
            const auto predictorAt = [&](std::size_t t) -> const Predictor& {
                std::vector<std::size_t> visible;
                for (std::size_t i = 0; i < helpers.size() && visible.size() < kMaxHelpers; ++i) {
                    if (input_.valid(t, helpers[i].marker)) visible.push_back(i);
                }
                const auto found = learned.find(visible);
                if (found != learned.end()) return found->second;
                return learned.emplace(visible, learn(m, helpers, visible)).first->second;
            };
            for (const Gap& gap : gaps) fillGap(m, gap, predictorAt, result);
        }
        return result;
    }

private:
    static constexpr std::size_t kMaxHelpers = 6;
    static constexpr std::size_t kMinExamples = 12;
    static constexpr std::size_t kMaxExamples = 160;

    const Sequence& input_;
    Sequence linear_;
    std::vector<std::size_t> markers_;  ///< Those measured at least once.
    std::vector<Body> bodies_;

    std::vector<std::size_t> measuredMarkers() const {
        std::vector<std::size_t> markers;
        for (std::size_t m = 0; m < input_.markers(); ++m) {
            if (linear_.valid(0, m)) markers.push_back(m);
        }
        return markers;
    }

    Eigen::Vector3d inBody(std::size_t t, std::size_t m) const {
        return bodies_[t].rotation * (toEigen(input_.point(t, m)) - bodies_[t].centre);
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

    Points helperPoints(const Predictor& p, std::size_t t) const {
        Points points(3, static_cast<Eigen::Index>(p.helpers.size()));
        for (std::size_t i = 0; i < p.helpers.size(); ++i) points.col(static_cast<Eigen::Index>(i)) = inBody(t, p.helpers[i].marker);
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
                if (input_.valid(t, marker) && (bodies_[t].known || !p.helpers.empty()) &&
                    std::all_of(p.helpers.begin(), p.helpers.end(), [&](const Helper& h) { return input_.valid(t, h.marker); })) {
                    examples.push_back(t);
                }
            }
            if (examples.size() >= kMinExamples || p.helpers.empty()) break;
        }
        if (examples.empty()) return p;
        if (examples.size() > kMaxExamples) {
            std::vector<std::size_t> kept(kMaxExamples);
            for (std::size_t i = 0; i < kMaxExamples; ++i) kept[i] = examples[i * examples.size() / kMaxExamples];
            examples = std::move(kept);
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
        for (const std::size_t t : examples) points.push_back(helperPoints(p, t));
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
        for (Eigen::Index r = 0; r < rows; ++r) {
            const Points& q = points[static_cast<std::size_t>(r)];
            const Local local = align(p, q);
            y.row(r) = local.apply(inBody(examples[static_cast<std::size_t>(r)], marker)).transpose();
            const Points moved = (local.rotation * (q.colwise() - local.from)).colwise() + local.to;
            x.row(r) = moved.reshaped().transpose();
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
        const Eigen::MatrixXd fitted = p.slope.size() > 0
            ? Eigen::MatrixXd(((x.rowwise() - p.helperMean.transpose()) * p.slope.transpose()).rowwise() + p.mean.transpose())
            : Eigen::MatrixXd(p.mean.transpose().replicate(rows, 1));
        const Eigen::MatrixXd misses = y - fitted;
        double change = 0, time = 0;
        for (Eigen::Index r = 1; r < rows; ++r) {
            const auto lag = static_cast<double>(examples[static_cast<std::size_t>(r)] - examples[static_cast<std::size_t>(r - 1)]);
            if (lag > 24) continue;
            change += (misses.row(r) - misses.row(r - 1)).squaredNorm();
            time += lag * lag;
        }
        if (time > 0) p.drift = std::sqrt(change / time);
        if (rows >= static_cast<Eigen::Index>(kMinExamples)) p.error = std::sqrt(squares / static_cast<double>(rows));
        return p;
    }

    static Eigen::MatrixXd fitSlope(const Eigen::MatrixXd& x, const Eigen::MatrixXd& y) {
        constexpr double kRidgeMm2 = 1;
        const Eigen::MatrixXd a = x.rowwise() - x.colwise().mean(), b = y.rowwise() - y.colwise().mean();
        const Eigen::MatrixXd square =
            a.transpose() * a + kRidgeMm2 * static_cast<double>(x.rows()) * Eigen::MatrixXd::Identity(x.cols(), x.cols());
        return square.llt().solve(a.transpose() * b).transpose();
    }

    /// The marker as predicted in the helpers' frame, and that frame.
    std::pair<Eigen::Vector3d, Local> predictLocal(const Predictor& p, std::size_t t) const {
        const Points points = helperPoints(p, t);
        const Local local = align(p, points);
        Eigen::Vector3d value = p.mean;
        if (p.slope.size() > 0) {
            const Points moved = (local.rotation * (points.colwise() - local.from)).colwise() + local.to;
            value += p.slope * (moved.reshaped() - p.helperMean);
        }
        return {value, local};
    }

    template <typename PredictorAt>
    void fillGap(std::size_t m, const Gap& gap, const PredictorAt& predictorAt, Estimate& result) const {
        // How far a predictor misses the measured point on each side of the gap. Blending that
        // miss across the gap makes the fill meet both points, and follows slow drift. It must
        // be the same predictor as in the gap: a miss measured with other helpers says little.
        struct Misses {
            std::optional<Eigen::Vector3d> before, after;
        };
        std::map<const Predictor*, Misses> known;
        const auto missAt = [&](const Predictor& p, std::size_t t) -> std::optional<Eigen::Vector3d> {
            const bool visible = std::all_of(p.helpers.begin(), p.helpers.end(),
                                             [&](const Helper& h) { return input_.valid(t, h.marker); });
            if (!visible || (p.helpers.empty() && !bodies_[t].known)) return std::nullopt;
            const auto [value, local] = predictLocal(p, t);
            return local.apply(inBody(t, m)) - value;
        };
        for (std::size_t t = gap.begin; t < gap.end; ++t) {
            const Predictor& p = predictorAt(t);
            if (!std::isfinite(p.error) || (p.helpers.empty() && !bodies_[t].known)) continue;
            auto found = known.find(&p);
            if (found == known.end()) {
                Misses misses;
                if (gap.begin > 0) misses.before = missAt(p, gap.begin - 1);
                if (gap.end < input_.frames()) misses.after = missAt(p, gap.end);
                found = known.emplace(&p, misses).first;
            }
            const auto& [before, after] = found->second;
            auto [value, local] = predictLocal(p, t);
            const std::size_t sinceBefore = t + 1 - gap.begin, untilAfter = gap.end - t;
            const double u = static_cast<double>(sinceBefore) / static_cast<double>(sinceBefore + untilAfter);
            if (before && after) value += *before * (1 - u) + *after * u;
            else if (before) value += *before;
            else if (after) value += *after;
            result.fill.setPoint(t, m, fromEigen(bodies_[t].rotation.transpose() * local.undo(value) + bodies_[t].centre));

            double distance = kUnknown;  // To the nearest measured point that corrects this one.
            if (before) distance = static_cast<double>(sinceBefore);
            if (after) distance = std::min(distance, static_cast<double>(untilAfter));
            double error = p.error;
            if (std::isfinite(distance) && std::isfinite(p.drift)) error = std::min(error, p.drift * distance);
            result.error[t * input_.markers() + m] = std::hypot(error, kNoiseMm);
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
    explicit InterpolationErrors(const Sequence& input) : input_(input) {
        for (std::size_t m = 0; m < input.markers(); ++m) sharpness_.push_back(sharpness(m));
        std::size_t longest = 0;
        for (std::size_t m = 0; m < input.markers(); ++m) {
            for (const Gap& gap : findGaps(input, m)) {
                if (gap.begin > 0 && gap.end < input.frames()) longest = std::max(longest, gap.end - gap.begin);
            }
        }
        for (std::size_t span = 1; longest > 0; span *= 2) {
            Profile profile;
            profile.span = span;
            if (!measure(profile)) break;
            profiles_.push_back(profile);
            if (span >= longest) break;
        }
    }

    /// {linear, cubic} for a frame inside a gap that has measured points on both sides.
    std::array<double, 2> inside(std::size_t marker, const Gap& gap, std::size_t t) const {
        if (profiles_.empty()) return {kUnknown, kUnknown};
        const std::size_t span = gap.end - gap.begin;
        const std::size_t bin = binOf(t - gap.begin, span);
        std::size_t i = 0;
        while (i + 1 < profiles_.size() && profiles_[i].span < span) ++i;
        const Profile &high = profiles_[i], &low = profiles_[i > 0 ? i - 1 : 0];
        std::array<double, 2> errors{};
        for (std::size_t k = 0; k < 2; ++k) {
            // Interpolate between measured lengths, or extend the trend beyond the longest.
            const double a = low.error[k][bin], b = high.error[k][bin];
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

private:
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

void NeighbourFiller::predict(const Sequence& input, Sequence& output) const {
    output = LinearFiller().fill(input);
    if (input.frames() == 0) return;
    const Estimate estimate = NeighbourModel(input).fill();
    for (std::size_t t = 0; t < input.frames(); ++t) {
        for (std::size_t m = 0; m < input.markers(); ++m) {
            if (estimate.fill.valid(t, m)) output.setPoint(t, m, estimate.fill.point(t, m));
        }
    }
}

void BlendedFiller::predict(const Sequence& input, Sequence& output) const {
    const Sequence linear = LinearFiller().fill(input), cubic = CubicFiller().fill(input);
    const Estimate neighbour = NeighbourModel(input).fill();
    const InterpolationErrors errors(input);
    for (std::size_t m = 0; m < input.markers(); ++m) {
        if (!linear.valid(0, m)) continue;  // Never measured.
        for (const Gap& gap : findGaps(input, m)) {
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
