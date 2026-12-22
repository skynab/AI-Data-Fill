#include "datafill/fill_checks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace datafill {
namespace {

constexpr double kCompanionVariationMm = 25;  ///< Beyond this a marker does not move with another.
constexpr std::size_t kMaxCompanions = 5;
constexpr std::size_t kMinSamples = 30;

struct Limit {
    double times, plusMm;  ///< Suspicious above times * usual + plusMm.
};
/// By CheckKind. The added part keeps tiny differences on still markers from standing out.
constexpr std::array<Limit, 4> kLimits{{{3, 1}, {1.5, 1}, {3, 1}, {1.5, 5}}};

double usualOf(std::vector<double>& samples) {
    if (samples.empty()) return 0;
    const auto place = samples.begin() + static_cast<std::ptrdiff_t>(0.99 * static_cast<double>(samples.size() - 1));
    std::nth_element(samples.begin(), place, samples.end());
    return *place;
}

double step(const Sequence& s, std::size_t t, std::size_t m) { return length(s.point(t + 1, m) - s.point(t, m)); }

/// How much the step changes at frame t.
double bend(const Sequence& s, std::size_t t, std::size_t m) {
    return length((s.point(t + 1, m) - s.point(t, m)) - (s.point(t, m) - s.point(t - 1, m)));
}

struct Companion {
    std::size_t marker;
    double mean, variation, usual;
};

struct Habits {
    double speed = 0, bend = 0;
    std::vector<Companion> companions;
};

/// Speed and bend samples from measured frames only.
void collect(const Sequence& raw, std::size_t m, std::vector<double>& speeds, std::vector<double>& bends) {
    for (std::size_t t = 0; t + 1 < raw.frames(); ++t) {
        if (!raw.valid(t, m) || !raw.valid(t + 1, m)) continue;
        speeds.push_back(step(raw, t, m));
        if (t > 0 && raw.valid(t - 1, m)) bends.push_back(bend(raw, t, m));
    }
}

std::vector<Companion> findCompanions(const Sequence& raw, std::size_t m) {
    const std::size_t stride = std::max<std::size_t>(1, raw.frames() / 1000);
    std::vector<Companion> companions;
    for (std::size_t k = 0; k < raw.markers(); ++k) {
        if (k == m) continue;
        std::vector<double> distances;
        double sum = 0;
        for (std::size_t t = 0; t < raw.frames(); t += stride) {
            if (!raw.valid(t, m) || !raw.valid(t, k)) continue;
            distances.push_back(length(raw.point(t, m) - raw.point(t, k)));
            sum += distances.back();
        }
        if (distances.size() < kMinSamples) continue;
        const double mean = sum / static_cast<double>(distances.size());
        double squares = 0;
        for (double& d : distances) {
            d = std::abs(d - mean);
            squares += d * d;
        }
        const double variation = std::sqrt(squares / static_cast<double>(distances.size()));
        if (variation <= kCompanionVariationMm) companions.push_back({k, mean, variation, usualOf(distances)});
    }
    std::sort(companions.begin(), companions.end(), [](const Companion& a, const Companion& b) { return a.variation < b.variation; });
    if (companions.size() > kMaxCompanions) companions.resize(kMaxCompanions);
    return companions;
}

}  // namespace

std::vector<GapCheck> checkFills(const Sequence& raw, const Sequence& filled, const std::vector<FilledGap>& gaps) {
    // Markers with too few measured frames are judged by what is usual over all markers.
    std::vector<double> allSpeeds, allBends;
    std::vector<Habits> habits(raw.markers());
    std::vector<bool> own(raw.markers()), needed(raw.markers());
    for (const FilledGap& gap : gaps) needed[gap.marker] = true;
    for (std::size_t m = 0; m < raw.markers(); ++m) {
        std::vector<double> speeds, bends;
        collect(raw, m, speeds, bends);
        allSpeeds.insert(allSpeeds.end(), speeds.begin(), speeds.end());
        allBends.insert(allBends.end(), bends.begin(), bends.end());
        if (!needed[m]) continue;
        own[m] = bends.size() >= kMinSamples;
        habits[m] = {usualOf(speeds), usualOf(bends), findCompanions(raw, m)};
    }
    const double commonSpeed = usualOf(allSpeeds), commonBend = usualOf(allBends);

    std::vector<GapCheck> checks;
    for (const FilledGap& gap : gaps) {
        const std::size_t m = gap.marker;
        const Habits& h = habits[m];
        const double usualSpeed = own[m] ? h.speed : commonSpeed, usualBend = own[m] ? h.bend : commonBend;
        std::array<Finding, 4> worst;
        for (std::size_t k = 0; k < worst.size(); ++k) worst[k].kind = static_cast<CheckKind>(k);
        const auto see = [&](CheckKind kind, double value, double usual, std::size_t frame) {
            const Limit& limit = kLimits[static_cast<std::size_t>(kind)];
            const double severity = value / (limit.times * usual + limit.plusMm);
            Finding& f = worst[static_cast<std::size_t>(kind)];
            if (severity > f.severity) f = {kind, value, usual, severity, frame};
        };
        const auto known = [&](std::size_t t) { return t < filled.frames() && filled.valid(t, m); };
        const std::size_t before = gap.begin > 0 ? gap.begin - 1 : gap.begin;
        for (std::size_t t = before; t < gap.end; ++t) {
            if (known(t) && known(t + 1)) see(CheckKind::speed, step(filled, t, m), usualSpeed, std::max(t, gap.begin));
        }
        // The two frames either side of each join show a kink there; the rest is inside.
        for (std::size_t t = std::max<std::size_t>(before, 1); t <= gap.end; ++t) {
            if (!known(t - 1) || !known(t) || !known(t + 1)) continue;
            const bool atJoin = (gap.begin > 0 && t <= gap.begin) || t + 1 >= gap.end;
            see(atJoin ? CheckKind::jump : CheckKind::acceleration, bend(filled, t, m), usualBend,
                std::clamp(t, gap.begin, gap.end - 1));
        }
        std::size_t supported = 0;
        for (std::size_t t = gap.begin; t < gap.end; ++t) {
            bool any = false;
            for (const Companion& c : h.companions) {
                if (!raw.valid(t, c.marker)) continue;
                any = true;
                see(CheckKind::distance, std::abs(length(filled.point(t, m) - raw.point(t, c.marker)) - c.mean), c.usual, t);
            }
            supported += any;
        }

        GapCheck check;
        check.supported = static_cast<double>(supported) / static_cast<double>(gap.end - gap.begin);
        for (const Finding& f : worst) {
            check.severity = std::max(check.severity, f.severity);
            if (f.severity >= 1) check.findings.push_back(f);
        }
        std::sort(check.findings.begin(), check.findings.end(), [](const Finding& a, const Finding& b) { return a.severity > b.severity; });
        checks.push_back(std::move(check));
    }
    return checks;
}

}  // namespace datafill
