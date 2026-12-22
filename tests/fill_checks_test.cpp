#include "datafill/fill_checks.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <numbers>

#include "datafill/baselines.hpp"
#include "datafill/masker.hpp"
#include "datafill/synthetic.hpp"

namespace datafill {
namespace {

std::vector<FilledGap> gapsOf(const Sequence& raw) {
    std::vector<FilledGap> gaps;
    for (std::size_t m = 0; m < raw.markers(); ++m) {
        for (const Gap& gap : findGaps(raw, m)) gaps.push_back({m, gap.begin, gap.end});
    }
    return gaps;
}

/// Twelve 60-frame gaps on different markers, one at a time, filled with the true motion.
/// Adding `damage` to some of them makes fills whose faults are known exactly.
struct Case {
    Sequence raw, filled;
    std::vector<FilledGap> gaps;

    Case() : filled(source()) {
        raw = filled;
        for (std::size_t i = 0; i < 12; ++i) {
            gaps.push_back({i * 3 + 1, 100 + i * 70, 160 + i * 70});
            for (std::size_t t = gaps[i].begin; t < gaps[i].end; ++t) raw.setMissing(t, gaps[i].marker);
        }
    }
    static Sequence source() { return SyntheticSource(SyntheticConfig{}).load(3); }

    /// `size(u)` is how far to move the fill sideways, for u from 0 to 1 across the gap.
    void damage(std::size_t i, const std::function<double(double)>& size) {
        const FilledGap& g = gaps[i];
        for (std::size_t t = g.begin; t < g.end; ++t) {
            const double u = static_cast<double>(t + 1 - g.begin) / static_cast<double>(g.end + 1 - g.begin);
            // Sideways and up, as a move around a companion would leave its distance alone.
            const auto d = static_cast<float>(size(u) / std::sqrt(3.0));
            filled.setPoint(t, g.marker, filled.point(t, g.marker) + Vec3{d, d, d});
        }
    }
};

TEST(CheckFills, DamagedFillsAreFlaggedAndRankAboveGoodOnes) {
    Case c;
    c.damage(2, [](double) { return 40.0; });                                                  // A jump at both ends.
    c.damage(5, [](double u) { return std::abs(u - 0.5) < 0.009 ? 40.0 : 0.0; });             // A spike.
    c.damage(8, [](double u) { return 80 * std::pow(std::sin(std::numbers::pi * u), 2); });    // A smooth drift.
    const std::vector<GapCheck> checks = checkFills(c.raw, c.filled, c.gaps);
    double worstGood = 0;
    for (std::size_t i = 0; i < checks.size(); ++i) {
        if (i == 2 || i == 5 || i == 8) continue;
        EXPECT_TRUE(checks[i].findings.empty()) << "gap " << i;
        worstGood = std::max(worstGood, checks[i].severity);
    }
    for (const std::size_t i : {2u, 5u, 8u}) {
        ASSERT_FALSE(checks[i].findings.empty()) << "gap " << i;
        EXPECT_GT(checks[i].severity, worstGood);
    }
    const auto found = [&](std::size_t i, CheckKind kind) {
        return std::any_of(checks[i].findings.begin(), checks[i].findings.end(), [&](const Finding& f) { return f.kind == kind; });
    };
    EXPECT_TRUE(found(2, CheckKind::jump));
    EXPECT_TRUE(found(5, CheckKind::acceleration));
    EXPECT_TRUE(found(8, CheckKind::distance));
    EXPECT_FALSE(found(8, CheckKind::jump));
}

TEST(CheckFills, PointsAtTheWorstFrame) {
    Case c;
    const FilledGap g = c.gaps[4];
    c.filled.setPoint(g.begin + 20, g.marker, c.filled.point(g.begin + 20, g.marker) + Vec3{0, 60, 0});
    const std::vector<GapCheck> checks = checkFills(c.raw, c.filled, c.gaps);
    ASSERT_FALSE(checks[4].findings.empty());
    for (const Finding& f : checks[4].findings) {
        EXPECT_NEAR(static_cast<double>(f.frame), static_cast<double>(g.begin + 20), 1);
    }
}

TEST(CheckFills, SaysWhenNothingCouldSupportTheFill) {
    Case c;
    const FilledGap g = c.gaps[0];
    EXPECT_EQ(checkFills(c.raw, c.filled, c.gaps)[0].supported, 1);
    for (std::size_t m = 0; m < c.raw.markers(); ++m) {
        for (std::size_t t = g.begin; t < g.begin + 30; ++t) c.raw.setMissing(t, m);
    }
    EXPECT_EQ(checkFills(c.raw, c.filled, c.gaps)[0].supported, 0.5);
}

TEST(CheckFills, CatchesLargeErrorsWithFewFalseAlarms) {
    std::size_t good = 0, falseAlarms = 0, bad = 0, caught = 0;
    const LinearFiller linear;  // Makes plenty of large errors.
    const BlendedFiller blended;
    for (const Filler* filler : std::initializer_list<const Filler*>{&linear, &blended}) {
        for (std::size_t i = 0; i < 3; ++i) {
            const Sequence truth = SyntheticSource(SyntheticConfig{}).load(i);
            const Sequence raw = hidePoints(truth, {}, i), filled = filler->fill(raw);
            const std::vector<FilledGap> gaps = gapsOf(raw);
            const std::vector<GapCheck> checks = checkFills(raw, filled, gaps);
            for (std::size_t k = 0; k < gaps.size(); ++k) {
                double error = 0;
                for (std::size_t t = gaps[k].begin; t < gaps[k].end; ++t) {
                    error = std::max<double>(error, length(filled.point(t, gaps[k].marker) - truth.point(t, gaps[k].marker)));
                }
                const bool flagged = !checks[k].findings.empty();
                if (error < 5) ++good, falseAlarms += flagged;
                if (error > 40 && checks[k].supported == 1) ++bad, caught += flagged;
            }
        }
    }
    ASSERT_GT(good, 500u);
    ASSERT_GT(bad, 10u);
    EXPECT_LT(static_cast<double>(falseAlarms), 0.03 * static_cast<double>(good));
    EXPECT_GT(static_cast<double>(caught), 0.85 * static_cast<double>(bad));
}

TEST(CheckFills, HandlesGapsThatFillTheRecording) {
    Sequence raw(5, 2, 100), filled(5, 2, 100);
    for (std::size_t t = 0; t < 5; ++t) {
        raw.setPoint(t, 1, {0, 0, 0});
        filled.setPoint(t, 1, {0, 0, 0});
        filled.setPoint(t, 0, {static_cast<float>(t), 0, 0});
    }
    const std::vector<GapCheck> checks = checkFills(raw, filled, {{0, 0, 5}});
    ASSERT_EQ(checks.size(), 1u);
    EXPECT_EQ(checks[0].supported, 0);
    EXPECT_TRUE(checkFills(raw, filled, {}).empty());
}

}  // namespace
}  // namespace datafill
