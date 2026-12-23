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

TEST(WeightedPca, RecoversAMarkerOnATumblingBody) {
    std::vector<Path> paths;
    for (const Vec3 p : {vec(0, 0, 0), vec(100, 0, 0), vec(0, 120, 0), vec(0, 0, 90), vec(80, 70, 60)}) paths.push_back(onTumblingBody(p));
    const Sequence truth = record(300, paths);
    EXPECT_LT(worstError(truth, WeightedPcaFiller().fill(hide(truth, 4, 100, 180))), 0.1);
    EXPECT_LT(worstError(truth, WeightedPcaFiller().fill(hide(truth, 4, 0, 60))), 0.1);  // Touches the start.
}

TEST(WeightedPca, LearnsHowAMarkerShiftsWithItsHelpers) {
    // The hidden marker moves by half as much as one helper does, relative to the rest.
    const auto bend = [](double t) { return 30 * std::sin(0.13 * t); };
    const Sequence truth = record(400, {onTumblingBody(vec(0, 0, 0)), onTumblingBody(vec(100, 0, 0)), onTumblingBody(vec(0, 120, 0)),
                                        onTumblingBody(vec(0, 0, 90)),
                                        [&](double t) { return onTumblingBody(vec(60, 60 + bend(t), 0))(t); },
                                        [&](double t) { return onTumblingBody(vec(60, 30 + bend(t) / 2, 40))(t); }});
    const Sequence masked = hide(truth, 5, 150, 230);
    EXPECT_LT(worstError(truth, WeightedPcaFiller().fill(masked)), 3);
    EXPECT_GT(worstError(truth, LinearFiller().fill(masked)), 50);
}

TEST(WeightedPca, FallsBackToLinearWithoutHelpers) {
    const Sequence truth = record(50, {kLine, kCurve});
    const Sequence masked = hide(truth, 0, 10, 40);
    EXPECT_LT(worstError(truth, WeightedPcaFiller().fill(masked)), 1e-4);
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

/// Four markers on one tumbling body, one of them hidden.
Sequence tumbling(std::size_t frames) {
    return record(frames, {onTumblingBody({60, 10, 0}), onTumblingBody({-50, 0, 20}), onTumblingBody({0, 70, -30}),
                           onTumblingBody({10, -40, 50}), onTumblingBody({-30, 40, 60})});
}

TEST(Neighbour, RecoversMarkerOnTumblingBody) {
    const Sequence truth = tumbling(600);
    EXPECT_LT(worstError(truth, NeighbourFiller().fill(hide(truth, 0, 100, 400))), 0.2);
    EXPECT_LT(worstError(truth, NeighbourFiller().fill(hide(truth, 0, 0, 300))), 0.2) << "gap at the start";
    EXPECT_LT(worstError(truth, NeighbourFiller().fill(hide(truth, 0, 300, 600))), 0.2) << "gap at the end";
}

TEST(Neighbour, KeepsGoingWhenHelpersComeAndGo) {
    // No helper is visible for the whole gap, which makes the combined method fall back to
    // cubic. Three are always visible in any one frame.
    const Sequence truth = tumbling(600);
    Sequence masked = hide(truth, 0, 100, 400);
    masked = hide(hide(hide(hide(masked, 1, 120, 160), 2, 180, 220), 3, 240, 280), 4, 300, 340);
    const auto errorOnMarker0 = [&](const Filler& filler) {
        const Sequence filled = filler.fill(masked);
        double worst = 0;
        for (std::size_t t = 0; t < 600; ++t) worst = std::max<double>(worst, length(filled.point(t, 0) - truth.point(t, 0)));
        return worst;
    };
    EXPECT_LT(errorOnMarker0(NeighbourFiller()), 0.2);
    EXPECT_LT(errorOnMarker0(BlendedFiller()), 0.5);
    EXPECT_GT(errorOnMarker0(CombinedFiller()), 20);
}

TEST(Neighbour, StaysNearTheLastMeasurementInLongRecordings) {
    // The marker's place on the body changes slowly, and is far from its average at both
    // ends. Nothing else shows that, so the fill should stay close to where it last was.
    constexpr std::size_t kFrames = 6000;
    const Sequence body = tumbling(kFrames);
    Sequence truth(kFrames, body.markers() + 1, body.frameRate());
    for (std::size_t t = 0; t < kFrames; ++t) {
        for (std::size_t m = 0; m < body.markers(); ++m) truth.setPoint(t, m + 1, body.point(t, m));
        const double turn = 2 * 3.14159265 * static_cast<double>(t) / kFrames;
        truth.setPoint(t, 0, onTumblingBody({60, static_cast<float>(200 * std::cos(turn)), 0})(static_cast<double>(t)));
    }
    EXPECT_LT(worstError(truth, NeighbourFiller().fill(hide(truth, 0, 0, 40))), 30) << "gap at the start";
    EXPECT_LT(worstError(truth, NeighbourFiller().fill(hide(truth, 0, kFrames - 40, kFrames))), 30) << "gap at the end";
}

TEST(Neighbour, LearnsHowAMarkerShiftsAsItsNeighboursBend) {
    // The helpers' shape changes with one signal, and the marker moves with it.
    std::vector<Path> paths{[](double t) { return vec(100 + 3 * t, 40 * std::sin(0.05 * t), 0); }};
    for (int k = 0; k < 5; ++k) {
        paths.push_back([k](double t) {
            return vec(60 * k + 3 * t, (k == 4 ? 30 : 0) * std::sin(0.05 * t), 80 * (k % 2) + 50 * (k == 3));
        });
    }
    const Sequence truth = record(800, paths);
    const Sequence masked = hide(truth, 0, 200, 420);
    EXPECT_LT(worstError(truth, NeighbourFiller().fill(masked)) * 4, worstError(truth, RigidFiller().fill(masked)));
}

/// Largest change of step in the error inside or beside a gap: what shows as a jump.
double worstJump(const Sequence& truth, const Sequence& masked, const Sequence& filled) {
    Report report("");
    score(truth, masked, filled, report);
    return report.overall.worstJump;
}

TEST(Neighbour, DoesNotJumpWhenHelpersVanishMidGap) {
    SyntheticConfig config;
    config.sequences = 6;
    const SyntheticSource source(config);
    for (std::size_t i = 0; i < source.size(); ++i) {
        const Sequence truth = source.load(i);
        Sequence masked = truth;
        const std::size_t m = 3 * i + 4;
        for (std::size_t t = 400; t < 520; ++t) masked.setMissing(t, m);
        // Every marker near it disappears for the middle of the gap, then all of them for one frame.
        for (std::size_t k = 0; k < truth.markers(); ++k) {
            const bool near = k / 3 + 1 >= m / 3 && k / 3 <= m / 3 + 1;
            for (std::size_t t = 440; near && t < 480; ++t) masked.setMissing(t, k);
            masked.setMissing(500, k);
        }
        EXPECT_LT(worstJump(truth, masked, NeighbourFiller().fill(masked)), 30) << "sequence " << i;
        EXPECT_LT(worstJump(truth, masked, BlendedFiller().fill(masked)), 20) << "sequence " << i;
    }
}

TEST(Blended, RarelyJumpsOnRealisticGaps) {
    SyntheticConfig config;
    config.sequences = 4;
    const Report report = evaluate(SyntheticSource(config), BlendedFiller(), MaskConfig{}, 1);
    EXPECT_LT(report.overall.jumps, 20u);  // 100 to 300 before helpers were matched between frames.
}

TEST(Blended, FollowsWhicheverMethodSuitsTheGap) {
    // Alone, a marker can only be interpolated. A short gap on a smooth path suits cubic.
    const Sequence lone = record(600, {kCurve});
    const Sequence shortGap = hide(lone, 0, 280, 300);
    EXPECT_LT(worstError(lone, BlendedFiller().fill(shortGap)), 0.5);
    // With others on the same body, a long gap suits its neighbours.
    const Sequence together = tumbling(600);
    const Sequence longGap = hide(together, 0, 150, 400);
    EXPECT_LT(worstError(together, BlendedFiller().fill(longGap)), 0.5);
    EXPECT_GT(worstError(together, CubicFiller().fill(longGap)), 20);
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
