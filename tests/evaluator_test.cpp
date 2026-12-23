#include "datafill/evaluator.hpp"

#include <gtest/gtest.h>

#include <cmath>

#include "datafill/synthetic.hpp"

namespace datafill {
namespace {

/// Two markers on one segment, 100 mm apart, still, at 10 frames per second.
Sequence stillPair(std::size_t frames) {
    Sequence s(frames, 2, 10);
    s.segments = {0, 0};
    for (std::size_t t = 0; t < frames; ++t) {
        s.setPoint(t, 0, {0, 0, 0});
        s.setPoint(t, 1, {100, 0, 0});
    }
    return s;
}

const ReportRow& row(const std::vector<ReportRow>& rows, const std::string& label) {
    for (const ReportRow& r : rows) {
        if (r.label == label) return r;
    }
    throw std::runtime_error("no row " + label);
}

TEST(Evaluator, MatchesHandCalculatedErrors) {
    const Sequence truth = stillPair(10);
    Sequence masked = truth, filled = truth;
    for (std::size_t t = 4; t < 7; ++t) {
        masked.setMissing(t, 0);
        filled.setPoint(t, 0, {-3, 0, 0});  // Constant 3 mm error, stretching the pair by 3 mm.
    }
    Report report("test");
    score(truth, masked, filled, report);

    const Errors& e = row(report.byGapLength, "2-5 frames").errors;
    EXPECT_EQ(e.hidden, 3u);
    EXPECT_EQ(e.unfilled, 0u);
    EXPECT_EQ(e.position, (std::vector<double>{3, 3, 3}));
    EXPECT_EQ(e.edgeJump, (std::vector<double>{3, 3}));
    EXPECT_EQ(e.velocity, (std::vector<double>{30, 0, 0, 30}));
    EXPECT_EQ(e.acceleration, (std::vector<double>{300, 300, 0, 300, 300}));
    EXPECT_EQ(e.segment, (std::vector<double>{3, 3, 3}));

    EXPECT_EQ(report.overall.position, e.position);
    EXPECT_EQ(row(report.byMarkersMissing, "1 marker").errors.hidden, 3u);
    EXPECT_EQ(row(report.byGapPlacement, "interior").errors.hidden, 3u);
}

TEST(Evaluator, CountsJumpsButNotSmoothErrors) {
    const Sequence truth = stillPair(20);
    Sequence masked = truth, jumpy = truth, smooth = truth;
    for (std::size_t t = 4; t < 16; ++t) {
        masked.setMissing(t, 0);
        const Vec3 p = truth.point(t, 0);
        const float ramp = 15 * static_cast<float>(std::min(t - 3, 16 - t));  // Up to 90 mm off, 15 mm a frame.
        smooth.setPoint(t, 0, {p.x + ramp, p.y, p.z});
        jumpy.setPoint(t, 0, {p.x + (t < 10 ? 0.0f : 50.0f), p.y, p.z});
    }
    Report good("smooth"), bad("jumpy");
    score(truth, masked, smooth, good);
    score(truth, masked, jumpy, bad);
    EXPECT_EQ(good.overall.jumps, 0u);
    EXPECT_FLOAT_EQ(static_cast<float>(good.overall.worstJump), 15);
    EXPECT_EQ(bad.overall.jumps, 4u);  // Either side of the jump in the middle, and of the one at the end.
    EXPECT_FLOAT_EQ(static_cast<float>(bad.overall.worstJump), 50);
}

TEST(Evaluator, EdgeGapsHaveOneBoundary) {
    const Sequence truth = stillPair(10);
    for (const std::size_t t : {std::size_t{0}, std::size_t{9}}) {
        Sequence masked = truth, filled = truth;
        masked.setMissing(t, 0);
        filled.setPoint(t, 0, {0, 2, 0});
        Report report("test");
        score(truth, masked, filled, report);
        const Errors& e = row(report.byGapPlacement, "touches an end").errors;
        EXPECT_EQ(e.edgeJump, (std::vector<double>{2}));
        EXPECT_EQ(e.velocity, (std::vector<double>{20}));
        EXPECT_EQ(e.acceleration, (std::vector<double>{200}));
    }
}

TEST(Evaluator, CountsMarkersMissingAtOnce) {
    const Sequence truth = stillPair(10);
    Sequence masked = truth;
    masked.setMissing(4, 0);
    masked.setMissing(5, 0);
    masked.setMissing(5, 1);
    Report report("test");
    score(truth, masked, truth, report);
    EXPECT_EQ(row(report.byMarkersMissing, "1 marker").errors.hidden, 1u);
    EXPECT_EQ(row(report.byMarkersMissing, "2-4 markers").errors.hidden, 2u);
}

TEST(Evaluator, ReportsUnfilledPointsAndIgnoresOnesWithoutTruth) {
    Sequence truth = stillPair(10);
    truth.setMissing(2, 0);
    Sequence masked = truth;
    masked.setMissing(3, 0);
    Report report("test");
    score(truth, masked, masked, report);
    EXPECT_EQ(report.overall.hidden, 1u);
    EXPECT_EQ(report.overall.unfilled, 1u);
    EXPECT_TRUE(report.overall.position.empty());
}

TEST(Evaluator, PerfectFillScoresZero) {
    const Sequence truth = SyntheticSource({}).load(0);
    Report report("oracle");
    score(truth, hidePoints(truth, {}, 1), truth, report);
    EXPECT_GT(report.overall.hidden, 0u);
    for (const auto* samples : {&report.overall.position, &report.overall.velocity, &report.overall.acceleration,
                                &report.overall.edgeJump, &report.overall.segment}) {
        EXPECT_FALSE(samples->empty());
        EXPECT_EQ(mean(*samples), 0);
    }
}

TEST(Evaluator, EndToEndIsRepeatableAndBreakdownsAddUp) {
    SyntheticConfig config;
    config.sequences = 3;
    const SyntheticSource source(config);
    const Report a = evaluate(source, HoldFiller(), {}, 1);
    const Report b = evaluate(source, HoldFiller(), {}, 1);
    EXPECT_EQ(a.overall.position, b.overall.position);
    EXPECT_EQ(a.frames, 3000u);
    EXPECT_GT(mean(a.overall.position), 0);
    for (const auto* rows : {&a.byGapLength, &a.byMarkersMissing, &a.byGapPlacement}) {
        Errors total;
        for (const ReportRow& r : *rows) total.append(r.errors);
        EXPECT_EQ(total.hidden, a.overall.hidden);
        EXPECT_EQ(total.position.size(), a.overall.position.size());
        EXPECT_EQ(total.velocity.size(), a.overall.velocity.size());
    }
    EXPECT_FALSE(formatReport(a).empty());
}

TEST(Statistics, MeanAndPercentile) {
    EXPECT_EQ(mean({1, 2, 6}), 3);
    EXPECT_EQ(percentile({4, 1, 3, 2}, 0.5), 2.5);
    EXPECT_EQ(percentile({4, 1, 3, 2}, 1.0), 4);
    EXPECT_TRUE(std::isnan(mean({})));
    EXPECT_TRUE(std::isnan(percentile({}, 0.5)));
}

}  // namespace
}  // namespace datafill
