#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "datafill/sequence.hpp"

namespace datafill {

/// Which points of a raw recording are missing: frames * markers, in the order of Sequence.
struct GapPattern {
    std::size_t frames = 0, markers = 0;
    std::vector<std::uint8_t> missing;
};

/// Markers never measured in the recording do not count as missing: that is not a gap.
GapPattern gapPatternOf(const Sequence& recording);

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

    /// If set, gaps are copied from these real recordings instead of drawn with the weights
    /// above, so the same markers go missing together for as long as they really do. Stretches
    /// are laid over the recording at random until targetFraction is reached. Gaps longer than
    /// maxGap are left out, and a gap can be cut short where a stretch ends. A target far above
    /// the real share makes gaps pile up, so more markers are missing at once than really are.
    std::shared_ptr<const std::vector<GapPattern>> patterns;
};

/// Returns a copy of `clean` with extra points missing, in contiguous runs of 1 to
/// maxGap frames. Unless copied from real recordings, gap lengths are log-uniform, so short gaps are the most common.
/// The same input, config and seed always give the same gaps.
Sequence hidePoints(const Sequence& clean, const MaskConfig& config, std::uint64_t seed);

}  // namespace datafill
