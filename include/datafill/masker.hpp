#pragma once

#include <cstddef>
#include <cstdint>

#include "datafill/sequence.hpp"

namespace datafill {

struct MaskConfig {
    /// M: no hidden point is ever part of a longer gap than this, even where gaps meet.
    std::size_t maxGap = 60;

    /// Share of measured points to hide. The last gap placed can overshoot it,
    /// noticeably so in short windows. It can fall short if no more gaps fit.
    double targetFraction = 0.1;

    /// Largest number of markers in a group gap.
    std::size_t maxGroup = 8;

    /// Relative frequency of each kind of gap.
    double singleWeight = 0.55;      ///< One marker.
    double groupWeight = 0.30;       ///< Neighbouring markers together, as in an occlusion.
    double wholeFrameWeight = 0.05;  ///< Every marker.
    double edgeWeight = 0.10;        ///< One marker or a group, touching the start or end.
};

/// Returns a copy of `clean` with extra points missing, in contiguous runs of 1 to
/// maxGap frames. Gap lengths are log-uniform, so short gaps are the most common.
/// The same input, config and seed always give the same gaps.
Sequence hidePoints(const Sequence& clean, const MaskConfig& config, std::uint64_t seed);

}  // namespace datafill
