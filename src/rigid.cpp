#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include "alignment.hpp"
#include "datafill/baselines.hpp"

namespace datafill {
namespace {

struct Helper {
    std::size_t marker;
    double variation;  ///< Standard deviation of its distance to the missing marker, mm.
};

/// Markers whose distance to `marker` stays nearly constant, most rigid first.
std::vector<Helper> findHelpers(const Sequence& input, std::size_t marker, double maxVariation) {
    constexpr std::size_t kMinSharedFrames = 10;
    std::vector<Helper> helpers;
    for (std::size_t k = 0; k < input.markers(); ++k) {
        if (k == marker) continue;
        std::size_t count = 0;
        double mean = 0, squares = 0;
        for (std::size_t t = 0; t < input.frames(); ++t) {
            if (!input.valid(t, marker) || !input.valid(t, k)) continue;
            const double distance = length(input.point(t, marker) - input.point(t, k));
            const double delta = distance - mean;
            mean += delta / static_cast<double>(++count);
            squares += delta * (distance - mean);
        }
        if (count < kMinSharedFrames) continue;
        const double variation = std::sqrt(squares / static_cast<double>(count));
        if (variation <= maxVariation) helpers.push_back({k, variation});
    }
    std::sort(helpers.begin(), helpers.end(), [](const Helper& a, const Helper& b) { return a.variation < b.variation; });
    return helpers;
}

/// Moves the marker from its measured position at `from` to frame `to`, using the most
/// rigid helpers visible in both frames. Empty if there are none.
std::optional<Vec3> carry(const Sequence& input, std::size_t marker, const std::vector<Helper>& helpers,
                          std::size_t maxHelpers, std::size_t from, std::size_t to) {
    std::vector<Helper> usable;
    for (const Helper& h : helpers) {
        if (usable.size() == maxHelpers) break;
        if (input.valid(from, h.marker) && input.valid(to, h.marker)) usable.push_back(h);
    }
    if (usable.empty()) return std::nullopt;

    constexpr double kSensorNoiseMm = 0.1;
    constexpr double kWeightFloorMm = 1;  // Stops near-perfect helpers from taking all the weight.
    const auto weight = [](const Helper& h) { return 1 / (h.variation * h.variation + kWeightFloorMm * kWeightFloorMm); };
    double total = 0, uncertainty = 0;
    Eigen::Vector3d centreFrom = Eigen::Vector3d::Zero(), centreTo = Eigen::Vector3d::Zero();
    for (const Helper& h : usable) {
        total += weight(h);
        uncertainty += weight(h) * (h.variation * h.variation + kSensorNoiseMm * kSensorNoiseMm);
        centreFrom += weight(h) * toEigen(input.point(from, h.marker));
        centreTo += weight(h) * toEigen(input.point(to, h.marker));
    }
    centreFrom /= total;
    centreTo /= total;
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const Helper& h : usable) {
        covariance += weight(h) * (toEigen(input.point(from, h.marker)) - centreFrom) *
                      (toEigen(input.point(to, h.marker)) - centreTo).transpose();
    }
    const Eigen::Matrix3d rotation = bestRotation(covariance, uncertainty);
    return fromEigen(centreTo + rotation * (toEigen(input.point(from, marker)) - centreFrom));
}

}  // namespace

void RigidFiller::predict(const Sequence& input, Sequence& output) const {
    const Sequence linear = LinearFiller().fill(input);
    for (std::size_t m = 0; m < input.markers(); ++m) {
        const std::vector<Gap> gaps = findGaps(input, m);
        if (gaps.empty() || !linear.valid(0, m)) continue;  // Nothing to fill, or never measured.
        const std::vector<Helper> helpers = findHelpers(input, m, config_.maxVariationMm);
        for (const Gap& gap : gaps) {
            const bool hasBefore = gap.begin > 0, hasAfter = gap.end < input.frames();
            for (std::size_t t = gap.begin; t < gap.end; ++t) {
                std::optional<Vec3> before, after;
                if (hasBefore) before = carry(input, m, helpers, config_.maxHelpers, gap.begin - 1, t);
                if (hasAfter) after = carry(input, m, helpers, config_.maxHelpers, gap.end, t);
                if (before && after) {
                    const float u =
                        static_cast<float>(t + 1 - gap.begin) / static_cast<float>(gap.end + 1 - gap.begin);
                    output.setPoint(t, m, *before * (1 - u) + *after * u);
                } else if (before || after) {
                    output.setPoint(t, m, before ? *before : *after);
                } else {
                    output.setPoint(t, m, linear.point(t, m));
                }
            }
        }
    }
}

void CombinedFiller::predict(const Sequence& input, Sequence& output) const {
    const Sequence rigid = RigidFiller().fill(input);
    const Sequence cubic = CubicFiller().fill(input);
    for (std::size_t m = 0; m < input.markers(); ++m) {
        const std::vector<Gap> gaps = findGaps(input, m);
        if (gaps.empty() || !cubic.valid(0, m)) continue;  // Nothing to fill, or never measured.
        const std::vector<Helper> trusted = findHelpers(input, m, config_.trustedVariationMm);
        for (const Gap& gap : gaps) {
            bool useRigid = gap.begin == 0 || gap.end == input.frames();
            if (!useRigid) {
                const auto visibleThroughout = [&](const Helper& h) {
                    for (std::size_t t = gap.begin - 1; t <= gap.end; ++t) {
                        if (!input.valid(t, h.marker)) return false;
                    }
                    return true;
                };
                const auto count = std::count_if(trusted.begin(), trusted.end(), visibleThroughout);
                useRigid = static_cast<std::size_t>(count) >= config_.minTrustedHelpers;
            }
            const Sequence& chosen = useRigid ? rigid : cubic;
            for (std::size_t t = gap.begin; t < gap.end; ++t) output.setPoint(t, m, chosen.point(t, m));
        }
    }
}

}  // namespace datafill
