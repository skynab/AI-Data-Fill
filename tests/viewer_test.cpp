#include "datafill/viewer.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

#include "datafill/baselines.hpp"
#include "datafill/masker.hpp"
#include "datafill/synthetic.hpp"

namespace datafill {
namespace {

Sequence walk(std::size_t frames, std::size_t markers) {
    Sequence s(frames, markers, 100);
    for (std::size_t t = 0; t < frames; ++t) {
        for (std::size_t m = 0; m < markers; ++m) s.setPoint(t, m, {static_cast<float>(t), static_cast<float>(m), 0.5f});
    }
    return s;
}

TEST(CompareFill, StatesMatchTheRawGapsExactly) {
    SyntheticConfig config;
    config.frames = 300;
    const Sequence raw = hidePoints(SyntheticSource(config).load(0), {}, 1), filled = LinearFiller().fill(raw);
    const FillComparison c = compareFill(raw, filled);
    std::size_t missing = 0, inRuns = 0;
    for (std::size_t t = 0; t < raw.frames(); ++t) {
        for (std::size_t m = 0; m < raw.markers(); ++m) {
            ASSERT_EQ(c.states[t * raw.markers() + m], raw.valid(t, m) ? PointState::measured : PointState::filled);
            missing += !raw.valid(t, m);
        }
    }
    for (const FilledRun& run : c.runs) inRuns += run.end - run.begin;
    EXPECT_EQ(c.filled, missing);
    EXPECT_EQ(inRuns, missing);
    EXPECT_EQ(c.stillMissing, 0u);
    EXPECT_EQ(c.changed, 0u);
}

TEST(CompareFill, SplitsAGapThatIsOnlyPartlyFilled) {
    Sequence raw = walk(10, 2), filled = raw;
    for (std::size_t t = 2; t < 8; ++t) raw.setMissing(t, 1);
    filled.setMissing(4, 1);
    const FillComparison c = compareFill(raw, filled);
    ASSERT_EQ(c.runs.size(), 3u);
    EXPECT_EQ(c.runs[1].begin, 4u);
    EXPECT_EQ(c.runs[1].end, 5u);
    EXPECT_EQ(c.runs[1].state, PointState::missing);
    EXPECT_EQ(c.runs[2].state, PointState::filled);
    EXPECT_EQ(c.filled, 5u);
    EXPECT_EQ(c.stillMissing, 1u);
}

TEST(CompareFill, CountsMeasuredPointsThatMovedOrVanished) {
    const Sequence raw = walk(10, 2);
    Sequence filled = raw;
    filled.setPoint(3, 0, {3, 0, 0.6f});
    filled.setMissing(5, 1);
    const FillComparison c = compareFill(raw, filled);
    EXPECT_EQ(c.changed, 2u);
    EXPECT_TRUE(c.runs.empty());
}

TEST(CompareFill, RejectsRecordingsThatDoNotMatch) {
    const Sequence raw = walk(10, 2);
    EXPECT_THROW(compareFill(raw, walk(9, 2)), std::invalid_argument);
    EXPECT_THROW(compareFill(raw, walk(10, 3)), std::invalid_argument);
    EXPECT_THROW(compareFill(raw, Sequence(10, 2, 50)), std::invalid_argument);
    Sequence renamed = raw;
    renamed.markerNames = {"a", "b"};
    EXPECT_THROW(compareFill(raw, renamed), std::invalid_argument);
}

TEST(ViewerPage, HoldsTheChosenFrames) {
    Sequence raw = walk(10, 1), filled = raw;
    raw.setMissing(5, 0);
    filled.setPoint(0, 0, {9, 9, 9});  // Changed, but outside the part shown.
    const std::string page = viewerPage(raw, filled, {"clip", 4, 3, nullptr});
    EXPECT_NE(page.find("\"frames\":3,\"firstFrame\":4,\"totalFrames\":10"), std::string::npos);
    EXPECT_NE(page.find("\"changed\":1"), std::string::npos);
    EXPECT_NE(page.find("\"runs\":[[0,1,2,2,"), std::string::npos);
    EXPECT_NE(page.find("\"states\":\"AQIB\""), std::string::npos);  // measured, filled, measured
    EXPECT_NE(viewerPage(raw, filled, {"clip", 8, 100, nullptr}).find("\"frames\":2,"), std::string::npos);
    EXPECT_THROW(viewerPage(raw, filled, {"clip", 10, 1, nullptr}), std::invalid_argument);
}

TEST(ViewerPage, ShowsErrorsWhenTheTruthIsKnown) {
    const Sequence truth = walk(10, 1);
    Sequence raw = truth, filled = truth;
    for (std::size_t t = 4; t < 6; ++t) raw.setMissing(t, 0);
    filled.setPoint(4, 0, {4, 3, 4.5f});  // 5 mm off; the next frame is exact.
    const std::string page = viewerPage(raw, filled, {"clip", 0, 0, &truth});
    EXPECT_NE(page.find(",2.5,5]]"), std::string::npos);
    EXPECT_NE(page.find("\"truth\":\""), std::string::npos);
    // The same gap, entered part-way through, keeps the result for the whole of it.
    EXPECT_NE(viewerPage(raw, filled, {"clip", 5, 0, &truth}).find(",2.5,5]]"), std::string::npos);
    EXPECT_EQ(viewerPage(raw, filled, {"clip", 0, 0, nullptr}).find("\"truth\":\""), std::string::npos);
    const Sequence shorter = walk(9, 1);
    EXPECT_THROW(viewerPage(raw, filled, {"clip", 0, 0, &shorter}), std::invalid_argument);
}

TEST(ViewerPage, NamesCannotBreakOutOfTheData) {
    Sequence raw = walk(2, 1);
    raw.markerNames = {"</script><b>\"\\"};
    const std::string page = viewerPage(raw, raw, {"<!--", 0, 0, nullptr});
    EXPECT_EQ(page.find("</script><b>"), std::string::npos);
    EXPECT_NE(page.find("\\u003c/script\\u003e\\u003cb\\u003e\\u0022\\u005c"), std::string::npos);
}

TEST(ViewerPage, UsesNothingFromTheNetwork) {
    const std::string page = viewerPage(walk(2, 1), walk(2, 1), {});
    for (const char* forbidden : {"http://", "https://", "src=", "@import", "fetch("}) {
        EXPECT_EQ(page.find(forbidden), std::string::npos) << forbidden;
    }
}

}  // namespace
}  // namespace datafill
