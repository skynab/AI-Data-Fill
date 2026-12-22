#include <vector>

#include "datafill/baselines.hpp"

namespace datafill {
namespace {

std::vector<std::size_t> measuredFrames(const Sequence& s, std::size_t marker) {
    std::vector<std::size_t> frames;
    for (std::size_t t = 0; t < s.frames(); ++t) {
        if (s.valid(t, marker)) frames.push_back(t);
    }
    return frames;
}

struct Vec3d {
    double x = 0, y = 0, z = 0;
};
Vec3d operator+(Vec3d a, Vec3d b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3d operator-(Vec3d a, Vec3d b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3d operator*(Vec3d a, double s) { return {a.x * s, a.y * s, a.z * s}; }
Vec3d wide(Vec3 v) { return {v.x, v.y, v.z}; }
Vec3 narrow(Vec3d v) { return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)}; }

/// Second derivatives at the knots of a natural cubic spline (Thomas algorithm).
std::vector<Vec3d> splineCurvature(const std::vector<double>& time, const std::vector<Vec3d>& value) {
    const std::size_t n = time.size();
    std::vector<Vec3d> curvature(n);
    if (n < 3) return curvature;
    std::vector<double> upper(n, 0.0);
    std::vector<Vec3d> rhs(n);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        const double before = time[i] - time[i - 1], after = time[i + 1] - time[i];
        const Vec3d slopeChange =
            (value[i + 1] - value[i]) * (1 / after) - (value[i] - value[i - 1]) * (1 / before);
        const double pivot = 2 * (before + after) - before * upper[i - 1];
        upper[i] = after / pivot;
        rhs[i] = (slopeChange * 6 - rhs[i - 1] * before) * (1 / pivot);
    }
    for (std::size_t i = n - 2; i > 0; --i) curvature[i] = rhs[i] - curvature[i + 1] * upper[i];
    return curvature;
}

/// Fills each gap with `inside(knot, t)`, where `knot` indexes the measured frame just
/// before the gap. Gaps at the ends hold the nearest measured point.
template <typename Inside>
void fillGaps(const Sequence& input, Sequence& output, std::size_t marker, const std::vector<std::size_t>& measured,
              const Inside& inside) {
    if (measured.empty()) return;
    for (std::size_t t = 0; t < measured.front(); ++t) output.setPoint(t, marker, input.point(measured.front(), marker));
    for (std::size_t t = measured.back() + 1; t < input.frames(); ++t) {
        output.setPoint(t, marker, input.point(measured.back(), marker));
    }
    for (std::size_t k = 0; k + 1 < measured.size(); ++k) {
        for (std::size_t t = measured[k] + 1; t < measured[k + 1]; ++t) output.setPoint(t, marker, inside(k, t));
    }
}

}  // namespace

void LinearFiller::predict(const Sequence& input, Sequence& output) const {
    for (std::size_t m = 0; m < input.markers(); ++m) {
        const std::vector<std::size_t> measured = measuredFrames(input, m);
        fillGaps(input, output, m, measured, [&](std::size_t k, std::size_t t) {
            const std::size_t a = measured[k], b = measured[k + 1];
            const float u = static_cast<float>(t - a) / static_cast<float>(b - a);
            return input.point(a, m) * (1 - u) + input.point(b, m) * u;
        });
    }
}

void CubicFiller::predict(const Sequence& input, Sequence& output) const {
    for (std::size_t m = 0; m < input.markers(); ++m) {
        const std::vector<std::size_t> measured = measuredFrames(input, m);
        std::vector<double> time;
        std::vector<Vec3d> value;
        for (std::size_t t : measured) {
            time.push_back(static_cast<double>(t));
            value.push_back(wide(input.point(t, m)));
        }
        const std::vector<Vec3d> curvature = splineCurvature(time, value);
        fillGaps(input, output, m, measured, [&](std::size_t k, std::size_t t) {
            const double h = time[k + 1] - time[k];
            const double b = (static_cast<double>(t) - time[k]) / h, a = 1 - b;
            return narrow(value[k] * a + value[k + 1] * b +
                          (curvature[k] * (a * a * a - a) + curvature[k + 1] * (b * b * b - b)) * (h * h / 6));
        });
    }
}

}  // namespace datafill
