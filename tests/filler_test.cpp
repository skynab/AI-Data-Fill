#include "datafill/filler.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>

#include "datafill/masker.hpp"
#include "datafill/synthetic.hpp"

namespace datafill {
namespace {

Sequence cleanSequence() {
    SyntheticConfig config;
    config.frames = 300;
    return SyntheticSource(config).load(0);
}

bool sameBits(const Sequence& a, const Sequence& b, std::size_t t, std::size_t m) {
    const Vec3 p = a.point(t, m), q = b.point(t, m);
    return std::memcmp(&p, &q, sizeof p) == 0;
}

/// Tries to break both guarantees: overwrites everything, and records any leak.
class HostileFiller : public Filler {
public:
    std::string name() const override { return "hostile"; }
    mutable std::size_t leaks = 0;

protected:
    void predict(const Sequence& input, Sequence& output) const override {
        for (std::size_t t = 0; t < input.frames(); ++t) {
            for (std::size_t m = 0; m < input.markers(); ++m) {
                const Vec3 p = input.point(t, m);
                if (!input.valid(t, m) && !(std::isnan(p.x) && std::isnan(p.y) && std::isnan(p.z))) ++leaks;
                output.setPoint(t, m, {-1, -2, -3});
            }
        }
    }
};

class NanFiller : public Filler {
public:
    std::string name() const override { return "nan"; }

protected:
    void predict(const Sequence& input, Sequence& output) const override {
        for (std::size_t m = 0; m < input.markers(); ++m) output.setPoint(0, m, {NAN, 0, 0});
    }
};

TEST(Filler, MeasuredPointsAreUnchangedBitForBit) {
    const Sequence clean = cleanSequence();
    const Sequence masked = hidePoints(clean, {}, 7);
    const Sequence filled = HostileFiller().fill(masked);
    std::size_t measured = 0, replaced = 0;
    for (std::size_t t = 0; t < clean.frames(); ++t) {
        for (std::size_t m = 0; m < clean.markers(); ++m) {
            if (masked.valid(t, m)) {
                ++measured;
                ASSERT_TRUE(sameBits(filled, clean, t, m));
            } else {
                ++replaced;
                ASSERT_EQ(filled.point(t, m).x, -1);
            }
        }
    }
    EXPECT_GT(measured, 0u);
    EXPECT_GT(replaced, 0u);
}

TEST(Filler, HiddenValuesNeverReachTheMethod) {
    const HostileFiller filler;
    filler.fill(hidePoints(cleanSequence(), {}, 7));
    EXPECT_EQ(filler.leaks, 0u);
}

TEST(Filler, ResultDoesNotDependOnHiddenValues) {
    // Two recordings that differ only where points are hidden must be filled identically.
    const Sequence masked = hidePoints(cleanSequence(), {}, 7);
    Sequence a = cleanSequence(), b = cleanSequence();
    for (std::size_t t = 0; t < masked.frames(); ++t) {
        for (std::size_t m = 0; m < masked.markers(); ++m) {
            if (masked.valid(t, m)) continue;
            b.setPoint(t, m, {1e6f, -1e6f, 1e6f});
            a.setMissing(t, m);
            b.setMissing(t, m);
        }
    }
    const Sequence filledA = HoldFiller().fill(a), filledB = HoldFiller().fill(b);
    EXPECT_EQ(filledA.points(), filledB.points());
    EXPECT_EQ(filledA.validity(), filledB.validity());
}

TEST(Filler, NonFinitePredictionsStayMissing) {
    const Sequence filled = NanFiller().fill(Sequence(3, 2, 100));
    EXPECT_FALSE(filled.valid(0, 0));
}

TEST(HoldFiller, RepeatsNearestEarlierPoint) {
    Sequence s(5, 2, 100);
    s.setPoint(1, 0, {1, 0, 0});
    s.setPoint(3, 0, {3, 0, 0});
    const Sequence filled = HoldFiller().fill(s);
    const float expected[] = {1, 1, 1, 3, 3};
    for (std::size_t t = 0; t < 5; ++t) {
        EXPECT_EQ(filled.point(t, 0).x, expected[t]);
        EXPECT_FALSE(filled.valid(t, 1)) << "a marker that was never measured cannot be filled";
    }
}

}  // namespace
}  // namespace datafill
