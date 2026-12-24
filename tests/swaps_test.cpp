#include "datafill/swaps.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "datafill/masker.hpp"
#include "datafill/synthetic.hpp"

namespace datafill {
namespace {

/// Three markers to a segment: 0 to 2 on the pelvis, 3 to 5 on the chest, and so on.
Sequence clean(std::size_t index = 0) {
    SyntheticConfig config;
    config.frames = 800;
    return SyntheticSource(config).load(index);
}

Sequence withSwaps(Sequence s, std::vector<MarkerSwap> swaps) {
    undoSwaps(s, swaps);  // Doing and undoing are the same.
    return s;
}

bool same(const Sequence& a, const Sequence& b) {
    if (a.validity() != b.validity()) return false;
    for (std::size_t t = 0; t < a.frames(); ++t) {
        for (std::size_t m = 0; m < a.markers(); ++m) {
            if (a.valid(t, m) && length(a.point(t, m) - b.point(t, m)) != 0) return false;
        }
    }
    return true;
}

Sequence corrected(Sequence s) {
    undoSwaps(s, findSwaps(s));
    return s;
}

TEST(Swaps, FindsNothingInGoodRecordings) {
    for (std::size_t i = 0; i < 5; ++i) {
        EXPECT_TRUE(findSwaps(clean(i)).empty()) << i;
        EXPECT_TRUE(findSwaps(hidePoints(clean(i), {}, i)).empty()) << i;
    }
}

TEST(Swaps, FindsTheExactFrames) {
    const Sequence truth = clean();
    for (const std::size_t span : {2, 10, 100, 300}) {
        const std::vector<MarkerSwap> found = findSwaps(withSwaps(truth, {{12, 14, 200, 200 + span, 0}}));
        ASSERT_EQ(found.size(), 1u) << span;
        EXPECT_EQ(found[0].a, 12u);
        EXPECT_EQ(found[0].b, 14u);
        EXPECT_EQ(found[0].begin, 200u);
        EXPECT_EQ(found[0].end, 200 + span);
    }
}

TEST(Swaps, FindsThemAtTheStartAndEnd) {
    const Sequence truth = clean();
    EXPECT_TRUE(same(corrected(withSwaps(truth, {{3, 5, 0, 90, 0}})), truth));
    EXPECT_TRUE(same(corrected(withSwaps(truth, {{3, 5, 650, 800, 0}})), truth));
}

TEST(Swaps, FindsThemAfterAGapAndWhenOnlyOneIsSeen) {
    Sequence truth = clean();
    for (std::size_t t = 280; t < 300; ++t) {
        truth.setMissing(t, 12);
        truth.setMissing(t, 13);
    }
    for (std::size_t t = 340; t < 400; ++t) truth.setMissing(t, 13);
    EXPECT_TRUE(same(corrected(withSwaps(truth, {{12, 13, 300, 450, 0}})), truth));
}

TEST(Swaps, UndoesSeveralIncludingThreeMarkersChangingPlaces) {
    const Sequence truth = clean();
    const Sequence bad = withSwaps(truth, {{0, 1, 100, 160, 0}, {30, 31, 120, 200, 0}, {12, 13, 400, 500, 0}, {13, 14, 400, 500, 0}});
    EXPECT_TRUE(same(corrected(bad), truth));
}

TEST(Swaps, CopesWithLittleToGoOn) {
    EXPECT_TRUE(findSwaps(Sequence()).empty());
    EXPECT_TRUE(findSwaps(Sequence(50, 3, 100)).empty());
    Sequence lone(3, 2, 100);
    lone.setPoint(0, 0, {1, 2, 3});
    lone.setPoint(2, 1, {4, 5, 6});
    EXPECT_NO_THROW(findSwaps(lone));
}

TEST(Swaps, CanBeCancelledAndRejectsBadSwaps) {
    SwapConfig config;
    config.progress = [](double) { return false; };
    Sequence s = clean();
    EXPECT_THROW(findSwaps(s, config), Cancelled);
    for (const MarkerSwap& bad : {MarkerSwap{1, 1, 0, 5, 0}, MarkerSwap{1, 99, 0, 5, 0}, MarkerSwap{1, 2, 5, 5, 0}, MarkerSwap{1, 2, 0, 801, 0}}) {
        EXPECT_THROW(undoSwaps(s, {bad}), std::invalid_argument);
    }
}

}  // namespace
}  // namespace datafill
