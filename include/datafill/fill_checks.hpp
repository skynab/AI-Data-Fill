#pragma once

#include <cstddef>
#include <vector>

#include "datafill/sequence.hpp"

namespace datafill {

/// Used by the viewer page too: do not renumber.
enum class CheckKind {
    jump = 0,          ///< A kink where the fill meets a measured point, mm per frame.
    speed = 1,         ///< mm per frame.
    acceleration = 2,  ///< Change of step between frames, inside the fill, mm per frame.
    distance = 3,      ///< Change in distance to a measured marker that normally moves with it, mm.
};

struct Finding {
    CheckKind kind = CheckKind::jump;
    double value = 0;       ///< Largest seen in the fill.
    double usual = 0;       ///< What 99% of this marker's measured frames stay under.
    double severity = 0;    ///< 1 or more is suspicious. Comparable between checks.
    std::size_t frame = 0;  ///< Where the largest value is.
};

struct GapCheck {
    std::vector<Finding> findings;  ///< Suspicious ones only, worst first.
    double severity = 0;            ///< The highest of any check, suspicious or not.

    /// Share of the gap in which a marker that normally moves with this one was measured.
    /// Where there is none, a fill can be smooth and still be far from the truth.
    double supported = 0;
};

/// A filled gap: frames [begin, end) of one marker.
struct FilledGap {
    std::size_t marker = 0, begin = 0, end = 0;
};

/// Looks for signs that a fill is wrong, without knowing the true positions. Limits come
/// from how each marker moves where it was measured. A finding means "look here", and no
/// finding does not mean the fill is right.
std::vector<GapCheck> checkFills(const Sequence& raw, const Sequence& filled, const std::vector<FilledGap>& gaps);

}  // namespace datafill
