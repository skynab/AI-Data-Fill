#include "datafill/baselines.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>

#include "datafill/evaluator.hpp"
#include "datafill/synthetic.hpp"

namespace datafill {
namespace {

using Path = std::function<Vec3(double)>;

Sequence record(std::size_t frames, const std::vector<Path>& paths) {
    Sequence s(frames, paths.size(), 100);
    for (std::size_t t = 0; t < frames; ++t) {
        for (std::size_t m = 0; m < paths.size(); ++m) s.setPoint(t, m, paths[m](static_cast<double>(t)));
    }
    return s;
}

Sequence hide(Sequence s, std::size_t marker, std::size_t begin, std::size_t end) {
    for (std::size_t t = begin; t < end; ++t) s.setMissing(t, marker);
    return s;
}

double worstError(const Sequence& truth, const Sequence& filled) {
    double worst = 0;
    for (std::size_t t = 0; t < truth.frames(); ++t) {
        for (std::size_t m = 0; m < truth.markers(); ++m) {
            if (!filled.valid(t, m)) return HUGE_VAL;
            worst = std::max<double>(worst, length(truth.point(t, m) - filled.point(t, m)));
        }
    }
    return worst;
}

Vec3 vec(double x, double y, double z) {
    return {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
}

/// A point fixed to a body that turns through large angles about two axes while travelling.
Path onTumblingBody(Vec3 p) {
    return [p](double t) {
        const double a = 0.04 * t, b = 0.5 * std::sin(0.05 * t);
        const double x = std::cos(a) * p.x + std::sin(a) * p.z, z = -std::sin(a) * p.x + std::cos(a) * p.z;
        const double y = std::cos(b) * p.y - std::sin(b) * z, z2 = std::sin(b) * p.y + std::cos(b) * z;
        return vec(x + 5 * t, y + 40 * std::sin(0.1 * t), z2);
    };
}

const Path kLine = [](double t) { return vec(2 * t, 5 - t, 100); };
const Path kCurve = [](double t) { return vec(100 * std::sin(0.05 * t), 80 * std::cos(0.04 * t), 0); };

TEST(Linear, RecoversStraightLine) {
    const Sequence truth = record(50, {kLine});
    EXPECT_LT(worstError(truth, LinearFiller().fill(hide(truth, 0, 10, 40))), 1e-4);
}

TEST(Linear, HoldsAtTheEnds) {
    const Sequence truth = record(10, {kLine});
    const Sequence filled = LinearFiller().fill(hide(hide(truth, 0, 0, 3), 0, 8, 10));
    EXPECT_EQ(filled.point(0, 0).x, truth.point(3, 0).x);
    EXPECT_EQ(filled.point(9, 0).x, truth.point(7, 0).x);
}

TEST(Cubic, RecoversStraightLine) {
    const Sequence truth = record(50, {kLine});
    EXPECT_LT(worstError(truth, CubicFiller().fill(hide(truth, 0, 10, 40))), 1e-4);
}

TEST(Cubic, FollowsCurvesBetterThanLinear) {
    const Sequence truth = record(200, {kCurve});
    const Sequence masked = hide(truth, 0, 80, 100);
    const double cubic = worstError(truth, CubicFiller().fill(masked));
    EXPECT_LT(cubic, 0.5);
    EXPECT_LT(cubic * 10, worstError(truth, LinearFiller().fill(masked)));
}

TEST(Cubic, MatchesHandCalculatedSpline) {
    // Knots 0, 1, 0 at frames 0, 2, 4. The curvature at the middle knot is -0.75, so
    // the natural spline passes through 11/16 at frames 1 and 3.
    Sequence s(5, 1, 100);
    s.setPoint(0, 0, {0, 0, 0});
    s.setPoint(2, 0, {1, 0, 0});
    s.setPoint(4, 0, {0, 0, 0});
    const Sequence filled = CubicFiller().fill(s);
    EXPECT_FLOAT_EQ(filled.point(1, 0).x, 0.6875f);
    EXPECT_FLOAT_EQ(filled.point(3, 0).x, 0.6875f);
}

TEST(Rigid, RecoversMarkerOnTumblingBody) {
    const Sequence truth = record(200, {onTumblingBody({60, 10, 0}), onTumblingBody({-50, 0, 20}),
                                        onTumblingBody({0, 70, -30}), onTumblingBody({10, -40, 50})});
    EXPECT_LT(worstError(truth, RigidFiller().fill(hide(truth, 0, 60, 140))), 0.1);
    EXPECT_LT(worstError(truth, RigidFiller().fill(hide(truth, 0, 0, 60))), 0.1) << "gap at the start";
    EXPECT_LT(worstError(truth, RigidFiller().fill(hide(truth, 0, 140, 200))), 0.1) << "gap at the end";
}

TEST(Rigid, IgnoresMarkersOnOtherBodies) {
    const Sequence truth =
        record(200, {onTumblingBody({60, 10, 0}), onTumblingBody({-50, 0, 20}), onTumblingBody({0, 70, -30}),
                     onTumblingBody({10, -40, 50}), kCurve, [](double t) { return vec(0, 0, 300 * std::sin(0.03 * t)); }});
    EXPECT_LT(worstError(truth, RigidFiller().fill(hide(truth, 0, 60, 140))), 0.1);
}

TEST(Rigid, FewHelpersTranslateWithoutSpinning) {
    // Pure translation: one or two helpers cannot fix the rotation, and none should be invented.
    const auto offset = [](Vec3 o) { return Path([o](double t) { return kCurve(t) + o; }); };
    const std::vector<Path> paths{offset({0, 0, 0}), offset({50, 0, 0}), offset({100, 0, 0})};
    for (std::size_t markers : {2u, 3u}) {
        const Sequence truth = record(200, {paths.begin(), paths.begin() + markers});
        EXPECT_LT(worstError(truth, RigidFiller().fill(hide(truth, 0, 60, 140))), 0.01) << markers << " markers";
    }
}

TEST(Rigid, FallsBackToLinearWithoutHelpers) {
    Sequence masked = record(100, {onTumblingBody({60, 10, 0}), onTumblingBody({-50, 0, 20})});
    masked = hide(hide(masked, 0, 30, 50), 1, 30, 50);
    EXPECT_EQ(RigidFiller().fill(masked).points(), LinearFiller().fill(masked).points());
}

TEST(Combined, PicksOneMethodPerGap) {
    const Sequence truth = record(200, {onTumblingBody({60, 10, 0}), onTumblingBody({-50, 0, 20}),
                                        onTumblingBody({0, 70, -30}), onTumblingBody({10, -40, 50})});
    const auto fillsLike = [&](const Sequence& masked, const Filler& expected) {
        const Sequence a = CombinedFiller().fill(masked), b = expected.fill(masked);
        for (std::size_t t = 0; t < masked.frames(); ++t) {
            const Vec3 p = a.point(t, 0), q = b.point(t, 0);
            if (p.x != q.x || p.y != q.y || p.z != q.z) return false;
        }
        return true;
    };
    const Sequence helped = hide(truth, 0, 60, 140);
    EXPECT_TRUE(fillsLike(helped, RigidFiller()));
    EXPECT_FALSE(fillsLike(helped, CubicFiller()));

    // Two of the three helpers drop out for part of the gap, leaving too few.
    const Sequence unhelped = hide(hide(helped, 1, 100, 105), 2, 80, 90);
    EXPECT_TRUE(fillsLike(unhelped, CubicFiller()));

    const Sequence atEnd = hide(hide(hide(truth, 0, 140, 200), 1, 150, 160), 2, 170, 180);
    EXPECT_TRUE(fillsLike(atEnd, RigidFiller()));
}

TEST(Pca, RecoversCorrelatedMotion) {
    // Every marker is driven by the same two signals, so two components describe the shape.
    std::vector<Path> paths;
    for (int m = 0; m < 12; ++m) {
        const double angle = m * 0.55;
        paths.push_back([=](double t) {
            const double a = std::sin(0.11 * t), b = std::sin(0.07 * t + 1);
            return vec(300 * std::cos(angle) + 30 * a * std::cos(3 * angle) + 3 * t,
                       300 * std::sin(angle) + 30 * b * std::sin(2 * angle), 40 * a * std::sin(5 * angle) + 20 * b);
        });
    }
    const Sequence truth = record(400, paths);
    const Sequence masked = hide(hide(truth, 0, 150, 210), 5, 180, 240);
    // Not exact: aligning a changing shape is slightly nonlinear.
    EXPECT_LT(worstError(truth, PcaFiller().fill(masked)), 5);
    EXPECT_GT(worstError(truth, LinearFiller().fill(masked)), 70);
}

class EveryBaseline : public testing::TestWithParam<std::size_t> {
protected:
    std::unique_ptr<Filler> filler = std::move(allBaselines()[GetParam()]);
};

TEST_P(EveryBaseline, FillsEveryGapAndKeepsMeasuredPoints) {
    SyntheticConfig config;
    config.frames = 300;
    const Sequence truth = SyntheticSource(config).load(0);
    const Sequence masked = hidePoints(truth, {}, 1);
    const Sequence filled = filler->fill(masked);
    for (std::size_t t = 0; t < truth.frames(); ++t) {
        for (std::size_t m = 0; m < truth.markers(); ++m) {
            ASSERT_TRUE(filled.valid(t, m));
            if (masked.valid(t, m)) ASSERT_EQ(filled.point(t, m).x, truth.point(t, m).x);
        }
    }
}

TEST_P(EveryBaseline, HandlesDegenerateInput) {
    EXPECT_EQ(filler->fill(Sequence()).frames(), 0u);
    EXPECT_EQ(filler->fill(Sequence(5, 0, 100)).frames(), 5u);
    EXPECT_FALSE(filler->fill(Sequence(5, 2, 100)).valid(0, 0)) << "nothing measured";

    Sequence one(5, 2, 100);  // A single measured point in the whole recording.
    one.setPoint(2, 0, {1, 2, 3});
    const Sequence filled = filler->fill(one);
    for (std::size_t t = 0; t < 5; ++t) {
        EXPECT_NEAR(filled.point(t, 0).y, 2, 1e-4);
        EXPECT_FALSE(filled.valid(t, 1));
    }
}

INSTANTIATE_TEST_SUITE_P(Baselines, EveryBaseline, testing::Range<std::size_t>(0, allBaselines().size()),
                         [](const auto& info) { return allBaselines()[info.param]->name(); });

}  // namespace
}  // namespace datafill
