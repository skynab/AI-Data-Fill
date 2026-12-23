#include "datafill/sequence.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace datafill {

float length(Vec3 v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }

bool isFinite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

Sequence::Sequence(std::size_t frames, std::size_t markers, float frameRate)
    : frames_(frames),
      markers_(markers),
      frameRate_(frameRate),
      points_(frames * markers * 3, std::numeric_limits<float>::quiet_NaN()),
      valid_(frames * markers, 0) {
    if (!(frameRate > 0)) throw std::invalid_argument("frame rate must be positive");
}

void Sequence::setPoint(std::size_t frame, std::size_t marker, Vec3 p) {
    const std::size_t i = index(frame, marker);
    points_[i * 3] = p.x;
    points_[i * 3 + 1] = p.y;
    points_[i * 3 + 2] = p.z;
    valid_[i] = 1;
}

void Sequence::setMissing(std::size_t frame, std::size_t marker) {
    const std::size_t i = index(frame, marker);
    for (std::size_t k = 0; k < 3; ++k) points_[i * 3 + k] = std::numeric_limits<float>::quiet_NaN();
    valid_[i] = 0;
}

std::vector<Gap> findGaps(const Sequence& sequence, std::size_t marker) {
    std::vector<Gap> gaps;
    for (std::size_t t = 0; t < sequence.frames(); ++t) {
        if (sequence.valid(t, marker)) continue;
        const std::size_t begin = t;
        while (t < sequence.frames() && !sequence.valid(t, marker)) ++t;
        gaps.push_back({begin, t});
    }
    return gaps;
}

std::size_t countAlreadyFilled(const Sequence& sequence) {
    std::size_t count = 0;
    for (const FilledGap& gap : sequence.alreadyFilled) {
        for (std::size_t t = gap.begin; t < gap.end; ++t) count += sequence.valid(t, gap.marker);
    }
    return count;
}

void hideAlreadyFilled(Sequence& sequence) {
    for (const FilledGap& gap : sequence.alreadyFilled) {
        for (std::size_t t = gap.begin; t < gap.end; ++t) sequence.setMissing(t, gap.marker);
    }
    sequence.alreadyFilled.clear();
}

}  // namespace datafill
