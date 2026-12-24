#include "datafill/engine.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "datafill/baselines.hpp"
#include "datafill/masker.hpp"
#include "datafill/synthetic.hpp"

namespace datafill {
namespace {

Sequence gappy() {
    SyntheticConfig config;
    config.frames = 600;
    Sequence s = hidePoints(SyntheticSource(config).load(0), {}, 1);
    for (std::size_t t = 0; t < s.frames(); ++t) s.setMissing(t, 7);  // Never measured.
    return s;
}

/// Compares bits, so that missing points, which are NaN, can be equal.
bool same(const Sequence& a, const Sequence& b) {
    if (a.validity() != b.validity()) return false;
    for (std::size_t t = 0; t < a.frames(); ++t) {
        for (std::size_t m = 0; m < a.markers(); ++m) {
            if (a.valid(t, m) && length(a.point(t, m) - b.point(t, m)) != 0) return false;
        }
    }
    return a.markerNames == b.markerNames;
}

TEST(Engine, FillsAndChecksEveryGap) {
    const Sequence raw = gappy();
    const FillResult result = fillGaps(raw);
    EXPECT_FALSE(result.cancelled);
    EXPECT_TRUE(same(result.filled, BlendedFiller().fill(raw)));
    std::vector<FilledGap> gaps;
    for (std::size_t m = 0; m < raw.markers(); ++m) {
        if (m == 7) continue;
        for (const Gap& gap : findGaps(raw, m)) gaps.push_back({m, gap.begin, gap.end});
    }
    ASSERT_EQ(result.gaps.size(), gaps.size());
    const std::vector<GapCheck> checks = checkFills(raw, result.filled, gaps);
    for (std::size_t i = 0; i < gaps.size(); ++i) {
        EXPECT_EQ(result.gaps[i].gap.marker, gaps[i].marker);
        EXPECT_EQ(result.gaps[i].gap.begin, gaps[i].begin);
        EXPECT_EQ(result.gaps[i].gap.end, gaps[i].end);
        EXPECT_EQ(result.gaps[i].check.severity, checks[i].severity);
        EXPECT_EQ(result.gaps[i].suspicious(), checks[i].severity >= 1);
    }
}

TEST(Engine, LeavingGapsOutDoesNotChangeTheRest) {
    const Sequence raw = gappy(), all = fillGaps(raw).filled;
    FillOptions options;
    options.maxGap = 20;
    options.markers = {30, 2, 7, 11, 2};
    const FillResult result = fillGaps(raw, options);
    std::size_t filled = 0, left = 0;
    for (std::size_t m = 0; m < raw.markers(); ++m) {
        const bool chosen = m == 2 || m == 11 || m == 30;
        for (const Gap& gap : findGaps(raw, m)) {
            const bool wanted = chosen && gap.end - gap.begin <= 20;
            ++(wanted ? filled : left);
            for (std::size_t t = gap.begin; t < gap.end; ++t) {
                ASSERT_EQ(result.filled.valid(t, m), wanted);
                if (wanted) ASSERT_EQ(length(result.filled.point(t, m) - all.point(t, m)), 0);
            }
        }
    }
    EXPECT_GT(filled, 0u);
    EXPECT_GT(left, 0u);
    EXPECT_EQ(result.gaps.size(), filled);
}

TEST(Engine, ProgressRisesFromZeroToOne) {
    std::vector<double> seen;
    FillOptions options;
    options.progress = [&](double done) {
        seen.push_back(done);
        return true;
    };
    EXPECT_FALSE(fillGaps(gappy(), options).cancelled);
    ASSERT_GT(seen.size(), 20u);
    EXPECT_EQ(seen.front(), 0);
    EXPECT_EQ(seen.back(), 1);
    EXPECT_TRUE(std::is_sorted(seen.begin(), seen.end()));
}

TEST(Engine, CanBeCancelledAtAnyPoint) {
    const Sequence raw = gappy();
    for (const double stopAt : {0.0, 0.05, 0.4, 0.85, 1.0}) {
        std::size_t callsAfter = 0;
        bool stopped = false;
        FillOptions options;
        options.progress = [&](double done) {
            callsAfter += stopped;
            stopped = stopped || done >= stopAt;
            return !stopped;
        };
        const FillResult result = fillGaps(raw, options);
        EXPECT_TRUE(result.cancelled) << stopAt;
        EXPECT_TRUE(same(result.filled, raw));
        EXPECT_TRUE(result.gaps.empty());
        EXPECT_EQ(callsAfter, 0u);
    }
}

TEST(Engine, PassesOnExceptionsFromProgress) {
    FillOptions options;
    options.progress = [](double done) -> bool {
        if (done > 0.3) throw std::runtime_error("host");
        return true;
    };
    EXPECT_THROW(fillGaps(gappy(), options), std::runtime_error);
}

TEST(Engine, CopesWithNothingToFill) {
    EXPECT_TRUE(fillGaps(Sequence()).gaps.empty());
    EXPECT_TRUE(fillGaps(Sequence(0, 5, 100)).gaps.empty());
    const Sequence neverMeasured(50, 5, 100);
    EXPECT_TRUE(same(fillGaps(neverMeasured).filled, neverMeasured));
    Sequence lone(50, 1, 100);
    lone.setPoint(10, 0, {1, 2, 3});
    const FillResult result = fillGaps(lone);
    EXPECT_EQ(result.gaps.size(), 2u);
    EXPECT_EQ(result.filled.point(49, 0).y, 2);
}

TEST(Engine, RejectsBadInput) {
    Sequence raw = gappy();
    FillOptions options;
    options.markers = {raw.markers()};
    EXPECT_THROW(fillGaps(raw, options), std::invalid_argument);
    raw.setPoint(3, 1, {0, std::numeric_limits<float>::quiet_NaN(), 0});
    EXPECT_THROW(fillGaps(raw), std::invalid_argument);
}

}  // namespace
}  // namespace datafill
