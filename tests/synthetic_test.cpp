#include "datafill/synthetic.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

namespace datafill {
namespace {

TEST(Synthetic, ShapeAndLabels) {
    const Sequence s = SyntheticSource({}).load(0);
    EXPECT_EQ(s.frames(), 1000u);
    EXPECT_EQ(s.markers(), 45u);
    EXPECT_EQ(s.markerNames.size(), 45u);
    EXPECT_EQ(s.segments.size(), 45u);
    EXPECT_EQ(s.points().size(), 1000u * 45 * 3);
    EXPECT_TRUE(std::all_of(s.validity().begin(), s.validity().end(), [](auto v) { return v == 1; }));
    EXPECT_TRUE(std::all_of(s.points().begin(), s.points().end(), [](float v) { return std::isfinite(v); }));
}

TEST(Synthetic, ReproducibleAndVaried) {
    const SyntheticSource source({});
    EXPECT_EQ(source.load(3).points(), source.load(3).points());
    EXPECT_NE(source.load(3).points(), source.load(4).points());
}

TEST(Synthetic, SegmentsAreRigidWithoutNoiseAndSkinMotion) {
    SyntheticConfig config;
    config.noiseMm = config.skinMotionMm = 0;
    const Sequence s = SyntheticSource(config).load(0);
    double betweenSegments = 0;
    for (std::size_t t = 1; t < s.frames(); ++t) {
        for (std::size_t m = 0; m + 1 < s.markers(); ++m) {
            const auto distance = [&](std::size_t frame) { return length(s.point(frame, m) - s.point(frame, m + 1)); };
            const double change = std::abs(distance(t) - distance(0));
            if (s.segments[m] == s.segments[m + 1]) {
                ASSERT_LT(change, 0.02);
            } else {
                betweenSegments = std::max(betweenSegments, change);
            }
        }
    }
    EXPECT_GT(betweenSegments, 20) << "joints should move";
}

TEST(Synthetic, MotionIsSmoothAndPlausiblyFast) {
    SyntheticConfig config;
    config.noiseMm = 0;
    const Sequence s = SyntheticSource(config).load(0);
    float fastest = 0;
    for (std::size_t t = 1; t < s.frames(); ++t) {
        for (std::size_t m = 0; m < s.markers(); ++m) {
            fastest = std::max(fastest, length(s.point(t, m) - s.point(t - 1, m)) * s.frameRate());
        }
    }
    EXPECT_GT(fastest, 500);    // mm/s
    EXPECT_LT(fastest, 15000);  // mm/s
}

}  // namespace
}  // namespace datafill
