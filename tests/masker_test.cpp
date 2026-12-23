#include "datafill/masker.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "datafill/synthetic.hpp"

namespace datafill {
namespace {

Sequence cleanSequence(std::size_t frames = 600) {
    SyntheticConfig config;
    config.frames = frames;
    return SyntheticSource(config).load(0);
}

struct MarkerGap {
    std::size_t marker, begin, end;
};

std::vector<MarkerGap> gaps(const Sequence& s) {
    std::vector<MarkerGap> found;
    for (std::size_t m = 0; m < s.markers(); ++m) {
        for (const Gap& g : findGaps(s, m)) found.push_back({m, g.begin, g.end});
    }
    return found;
}

double missingFraction(const Sequence& s) {
    const auto missing = std::count(s.validity().begin(), s.validity().end(), 0);
    return static_cast<double>(missing) / static_cast<double>(s.validity().size());
}

MaskConfig only(double MaskConfig::*weight) {
    MaskConfig config;
    config.singleWeight = config.groupWeight = config.wholeFrameWeight = config.edgeWeight = 0;
    config.*weight = 1;
    return config;
}

TEST(Masker, HiddenPointsAreErasedAndOthersKept) {
    const Sequence clean = cleanSequence();
    const Sequence masked = hidePoints(clean, {}, 1);
    for (std::size_t t = 0; t < clean.frames(); ++t) {
        for (std::size_t m = 0; m < clean.markers(); ++m) {
            if (masked.valid(t, m)) {
                ASSERT_EQ(masked.point(t, m).x, clean.point(t, m).x);
            } else {
                const Vec3 p = masked.point(t, m);
                ASSERT_TRUE(std::isnan(p.x) && std::isnan(p.y) && std::isnan(p.z));
            }
        }
    }
}

TEST(Masker, NoGapExceedsTheMaximumEvenWhenGapsMeet) {
    MaskConfig config;
    config.maxGap = 20;
    config.targetFraction = 0.5;  // Dense, so gaps often meet.
    for (std::uint64_t seed = 0; seed < 10; ++seed) {
        std::size_t longest = 0;
        for (const MarkerGap& g : gaps(hidePoints(cleanSequence(), config, seed))) longest = std::max(longest, g.end - g.begin);
        EXPECT_LE(longest, 20u);
        EXPECT_GE(longest, 15u);
    }
}

TEST(Masker, ReachesTargetFraction) {
    for (double target : {0.0, 0.05, 0.2}) {
        MaskConfig config;
        config.targetFraction = target;
        const double actual = missingFraction(hidePoints(cleanSequence(2000), config, 3));
        EXPECT_GE(actual, target);
        EXPECT_LE(actual, target + 0.031);  // One whole-frame gap of 60 in 2000 frames is 3%.
    }
}

TEST(Masker, SameSeedSameGapsDifferentSeedDifferentGaps) {
    const Sequence clean = cleanSequence();
    EXPECT_EQ(hidePoints(clean, {}, 5).validity(), hidePoints(clean, {}, 5).validity());
    EXPECT_NE(hidePoints(clean, {}, 5).validity(), hidePoints(clean, {}, 6).validity());
}

TEST(Masker, WholeFrameGapsHideEveryMarker) {
    const Sequence masked = hidePoints(cleanSequence(), only(&MaskConfig::wholeFrameWeight), 1);
    std::size_t emptyFrames = 0;
    for (std::size_t t = 0; t < masked.frames(); ++t) {
        std::size_t missing = 0;
        for (std::size_t m = 0; m < masked.markers(); ++m) missing += masked.valid(t, m) ? 0 : 1;
        EXPECT_TRUE(missing == 0 || missing == masked.markers());
        emptyFrames += missing > 0 ? 1 : 0;
    }
    EXPECT_GT(emptyFrames, 0u);
}

TEST(Masker, EdgeGapsTouchAnEnd) {
    // Every marker can hold only two such gaps, so keep the target within reach.
    MaskConfig config = only(&MaskConfig::edgeWeight);
    config.targetFraction = 0.02;
    const Sequence masked = hidePoints(cleanSequence(), config, 1);
    const std::vector<MarkerGap> found = gaps(masked);
    EXPECT_FALSE(found.empty());
    for (const MarkerGap& g : found) EXPECT_TRUE(g.begin == 0 || g.end == masked.frames());
}

TEST(Masker, GroupGapsHideNeighbours) {
    MaskConfig config = only(&MaskConfig::groupWeight);
    config.targetFraction = 1e-9;  // Exactly one gap.
    config.maxGroup = 2;
    const Sequence clean = cleanSequence();
    const std::vector<MarkerGap> found = gaps(hidePoints(clean, config, 1));
    ASSERT_EQ(found.size(), 2u);
    EXPECT_EQ(found[0].begin, found[1].begin);
    EXPECT_EQ(found[0].end, found[1].end);
    const std::size_t t = found[0].begin, a = found[0].marker, b = found[1].marker;
    const auto isNearest = [&](std::size_t from, std::size_t to) {
        for (std::size_t m = 0; m < clean.markers(); ++m) {
            if (m != from && length(clean.point(t, m) - clean.point(t, from)) <
                                 length(clean.point(t, to) - clean.point(t, from))) {
                return false;
            }
        }
        return true;
    };
    EXPECT_TRUE(isNearest(a, b) || isNearest(b, a));
}

TEST(Masker, KeepsRealGapsAndDoesNotExtendThemPastTheMaximum) {
    Sequence clean = cleanSequence();
    for (std::size_t t = 100; t < 160; ++t) clean.setMissing(t, 0);
    MaskConfig config;
    config.targetFraction = 0.4;
    for (const MarkerGap& g : gaps(hidePoints(clean, config, 2))) {
        if (g.marker != 0 || g.begin > 100 || g.end < 160) continue;
        EXPECT_EQ(g.begin, 100u);
        EXPECT_EQ(g.end, 160u);
    }
}

TEST(Masker, ShortSequencesTerminateAndKeepOneFramePerMarker) {
    MaskConfig config;
    config.targetFraction = 0.99;
    const Sequence masked = hidePoints(cleanSequence(5), config, 1);
    for (const MarkerGap& g : gaps(masked)) EXPECT_LT(g.end - g.begin, 5u);
    EXPECT_EQ(missingFraction(hidePoints(cleanSequence(1), config, 1)), 0);
}

/// 45 markers, 2000 frames: 3 and 7 are missing together for 30 frames, 9 alone for 5 and, too
/// long to copy, 12 for 200. Marker 20 was never measured.
MaskConfig copying(const Sequence& like) {
    Sequence raw = cleanSequence(2000);
    for (std::size_t t = 500; t < 530; ++t) raw.setMissing(t, 3), raw.setMissing(t, 7);
    for (std::size_t t = 900; t < 905; ++t) raw.setMissing(t, 9);
    for (std::size_t t = 1200; t < 1400; ++t) raw.setMissing(t, 12);
    for (std::size_t t = 0; t < 2000; ++t) raw.setMissing(t, 20);
    EXPECT_EQ(raw.markers(), like.markers());
    MaskConfig config;
    config.targetFraction = 0.004;
    config.patterns = std::make_shared<const std::vector<GapPattern>>(std::vector{gapPatternOf(raw)});
    return config;
}

TEST(Masker, CopiesRealGaps) {
    const Sequence clean = cleanSequence(1000);
    const MaskConfig config = copying(clean);
    std::size_t whole = 0;
    for (std::uint64_t seed = 0; seed < 5; ++seed) {
        const Sequence masked = hidePoints(clean, config, seed);
        EXPECT_GE(missingFraction(masked), 0.004);
        EXPECT_EQ(masked.validity(), hidePoints(clean, config, seed).validity());
        for (const MarkerGap& g : gaps(masked)) {
            EXPECT_TRUE(g.marker == 3 || g.marker == 7 || g.marker == 9) << g.marker;
            EXPECT_LE(g.end - g.begin, 60u);
            whole += g.end - g.begin == 30;
        }
        for (std::size_t t = 0; t < masked.frames(); ++t) EXPECT_EQ(masked.valid(t, 3), masked.valid(t, 7));
    }
    EXPECT_GT(whole, 0u);
}

TEST(Masker, CopiesGapsIntoShorterAndLongerRecordings) {
    for (const std::size_t frames : {150u, 3000u}) {
        const Sequence clean = cleanSequence(frames);
        EXPECT_GT(missingFraction(hidePoints(clean, copying(clean), 1)), 0) << frames;
    }
}

TEST(Masker, RejectsPatternsThatDoNotMatch) {
    const Sequence clean = cleanSequence(100);
    MaskConfig config;
    config.patterns = std::make_shared<const std::vector<GapPattern>>(std::vector{gapPatternOf(Sequence(100, 3, 100))});
    EXPECT_THROW(hidePoints(clean, config, 1), std::invalid_argument);
    config.patterns = std::make_shared<const std::vector<GapPattern>>();
    EXPECT_THROW(hidePoints(clean, config, 1), std::invalid_argument);
}

TEST(Masker, RejectsBadConfig) {
    const Sequence clean = cleanSequence(10);
    MaskConfig config;
    config.maxGap = 0;
    EXPECT_THROW(hidePoints(clean, config, 1), std::invalid_argument);
    config = {};
    config.targetFraction = 1.5;
    EXPECT_THROW(hidePoints(clean, config, 1), std::invalid_argument);
    config = {};
    config.singleWeight = config.groupWeight = config.wholeFrameWeight = config.edgeWeight = 0;
    EXPECT_THROW(hidePoints(clean, config, 1), std::invalid_argument);
}

}  // namespace
}  // namespace datafill
