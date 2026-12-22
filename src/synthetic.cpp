#include "datafill/synthetic.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/random.hpp"

namespace datafill {
namespace {

struct Mat3 {
    std::array<Vec3, 3> rows{Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
};

float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3 operator*(const Mat3& m, Vec3 v) { return {dot(m.rows[0], v), dot(m.rows[1], v), dot(m.rows[2], v)}; }

Mat3 operator*(const Mat3& a, const Mat3& b) {
    Mat3 out;
    for (std::size_t r = 0; r < 3; ++r) {
        out.rows[r] = b.rows[0] * a.rows[r].x + b.rows[1] * a.rows[r].y + b.rows[2] * a.rows[r].z;
    }
    return out;
}

Mat3 rotation(double x, double y, double z) {
    const auto c = [](double a) { return static_cast<float>(std::cos(a)); };
    const auto s = [](double a) { return static_cast<float>(std::sin(a)); };
    const Mat3 rx{{Vec3{1, 0, 0}, Vec3{0, c(x), -s(x)}, Vec3{0, s(x), c(x)}}};
    const Mat3 ry{{Vec3{c(y), 0, s(y)}, Vec3{0, 1, 0}, Vec3{-s(y), 0, c(y)}}};
    const Mat3 rz{{Vec3{c(z), -s(z), 0}, Vec3{s(z), c(z), 0}, Vec3{0, 0, 1}}};
    return ry * rx * rz;
}

/// Smooth random signal, never larger than `amplitude`.
class Wave {
public:
    Wave(Random& random, double amplitude, double lowHz, double highHz) {
        for (Term& term : terms_) {
            term.amplitude = random.uniform(0.3, 1.0) * amplitude / static_cast<double>(terms_.size());
            term.omega = 2 * std::numbers::pi * random.uniform(lowHz, highHz);
            term.phase = random.uniform(0, 2 * std::numbers::pi);
        }
    }

    double at(double seconds) const {
        double sum = 0;
        for (const Term& term : terms_) sum += term.amplitude * std::sin(term.omega * seconds + term.phase);
        return sum;
    }

private:
    struct Term {
        double amplitude, omega, phase;
    };
    std::array<Term, 3> terms_;
};

struct Wave3 {
    Wave x, y, z;
    Wave3(Random& random, double amplitude, double lowHz, double highHz)
        : x(random, amplitude, lowHz, highHz),
          y(random, amplitude, lowHz, highHz),
          z(random, amplitude, lowHz, highHz) {}
};

struct SegmentSpec {
    const char* name;
    int parent;      ///< Always earlier in the table; -1 for the root.
    Vec3 joint;      ///< Joint position in the parent's frame, mm.
    Vec3 bone;       ///< Vector from the joint to the far end of the segment, mm.
    double radians;  ///< Largest joint rotation, per axis.
};

constexpr std::array<SegmentSpec, 15> kBody{{
    {"Pelvis", -1, {0, 0, 0}, {0, 100, 0}, 0.2},
    {"Chest", 0, {0, 100, 0}, {0, 400, 0}, 0.4},
    {"Head", 1, {0, 450, 0}, {0, 220, 0}, 0.6},
    {"LeftUpperArm", 1, {190, 380, 0}, {0, -290, 0}, 1.2},
    {"LeftForearm", 3, {0, -290, 0}, {0, -260, 0}, 1.2},
    {"LeftHand", 4, {0, -260, 0}, {0, -170, 0}, 0.6},
    {"RightUpperArm", 1, {-190, 380, 0}, {0, -290, 0}, 1.2},
    {"RightForearm", 6, {0, -290, 0}, {0, -260, 0}, 1.2},
    {"RightHand", 7, {0, -260, 0}, {0, -170, 0}, 0.6},
    {"LeftThigh", 0, {95, -40, 0}, {0, -430, 0}, 0.8},
    {"LeftShank", 9, {0, -430, 0}, {0, -420, 0}, 0.8},
    {"LeftFoot", 10, {0, -420, 0}, {0, -50, 180}, 0.4},
    {"RightThigh", 0, {-95, -40, 0}, {0, -430, 0}, 0.8},
    {"RightShank", 12, {0, -430, 0}, {0, -420, 0}, 0.8},
    {"RightFoot", 13, {0, -420, 0}, {0, -50, 180}, 0.4},
}};

struct Marker {
    std::size_t segment;
    Vec3 local;
    Wave3 skin;
};

}  // namespace

SyntheticSource::SyntheticSource(SyntheticConfig config) : config_(config) {
    if (config.frames == 0 || config.markersPerSegment == 0) {
        throw std::invalid_argument("synthetic sequences need at least one frame and one marker per segment");
    }
}

Sequence SyntheticSource::load(std::size_t index) const {
    if (index >= size()) throw std::out_of_range("synthetic sequence index");
    Random random(deriveSeed(config_.seed, index));

    const auto scale = static_cast<float>(random.uniform(0.85, 1.15));
    const Wave3 rootPosition(random, 1500, 0.03, 0.2);
    const Wave rootHeading(random, std::numbers::pi, 0.03, 0.15);

    std::vector<Wave3> joints;
    std::vector<Marker> markers;
    Sequence sequence(config_.frames, kBody.size() * config_.markersPerSegment, config_.frameRate);
    for (std::size_t s = 0; s < kBody.size(); ++s) {
        joints.emplace_back(random, kBody[s].radians, 0.1, 1.5);
        for (std::size_t k = 0; k < config_.markersPerSegment; ++k) {
            const Vec3 surface{static_cast<float>(random.uniform(-60, 60)), static_cast<float>(random.uniform(-20, 20)),
                               static_cast<float>(random.uniform(-60, 60))};
            const Vec3 along = kBody[s].bone * static_cast<float>(random.uniform(0.1, 0.9));
            markers.push_back({s, (along + surface) * scale, Wave3(random, config_.skinMotionMm, 0.3, 2.0)});
            sequence.markerNames.push_back(kBody[s].name + std::to_string(k + 1));
            sequence.segments.push_back(static_cast<int>(s));
        }
    }

    const auto noise = [&] { return static_cast<float>(config_.noiseMm * random.normal()); };
    std::array<Mat3, kBody.size()> orientation;
    std::array<Vec3, kBody.size()> origin;
    for (std::size_t t = 0; t < config_.frames; ++t) {
        const double time = static_cast<double>(t) / config_.frameRate;
        for (std::size_t s = 0; s < kBody.size(); ++s) {
            const Mat3 local = rotation(joints[s].x.at(time), joints[s].y.at(time), joints[s].z.at(time));
            if (kBody[s].parent < 0) {
                orientation[s] = rotation(0, rootHeading.at(time), 0) * local;
                origin[s] = {static_cast<float>(rootPosition.x.at(time)),
                             950 * scale + 0.05f * static_cast<float>(rootPosition.y.at(time)),
                             static_cast<float>(rootPosition.z.at(time))};
            } else {
                const auto parent = static_cast<std::size_t>(kBody[s].parent);
                orientation[s] = orientation[parent] * local;
                origin[s] = origin[parent] + orientation[parent] * (kBody[s].joint * scale);
            }
        }
        for (std::size_t m = 0; m < markers.size(); ++m) {
            const Marker& marker = markers[m];
            const Vec3 skin{static_cast<float>(marker.skin.x.at(time)), static_cast<float>(marker.skin.y.at(time)),
                            static_cast<float>(marker.skin.z.at(time))};
            const float nx = noise(), ny = noise(), nz = noise();
            sequence.setPoint(t, m,
                              origin[marker.segment] + orientation[marker.segment] * (marker.local + skin) +
                                  Vec3{nx, ny, nz});
        }
    }
    return sequence;
}

}  // namespace datafill
