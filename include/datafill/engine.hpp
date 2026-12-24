#pragma once

// For programs that fill gaps themselves: everything they need is here and in sequence.hpp.
//
// Positions must be in millimetres, because the limits inside are. Which axis is up does not
// matter. Nothing is written to disk or the screen, and nothing is kept between calls, so
// different threads can fill different recordings at the same time.

#include <cstddef>
#include <vector>

#include "datafill/fill_checks.hpp"
#include "datafill/progress.hpp"
#include "datafill/sequence.hpp"

namespace datafill {

struct FillOptions {
    /// Longest gap to fill, in frames. 0 for any length.
    std::size_t maxGap = 0;

    /// Markers to fill, by index. Empty for all. The others still help to fill these.
    std::vector<std::size_t> markers;

    /// Optional.
    Progress progress;
};

struct GapFill {
    FilledGap gap;
    GapCheck check;  ///< Signs that the fill is wrong. None does not mean it is right.

    bool suspicious() const { return !check.findings.empty(); }
};

struct FillResult {
    bool cancelled = false;     ///< If so, `filled` is the input, unchanged, and `gaps` is empty.
    Sequence filled;            ///< Measured points are exactly as they were.
    std::vector<GapFill> gaps;  ///< The gaps that were filled, by marker, then first frame.
};

/// Fills gaps with the `blended` method and checks each fill. Leaves out gaps the options
/// exclude, and markers that were never measured. The options never change how a gap is
/// filled, only whether it is.
///
/// Throws std::invalid_argument for a marker that does not exist, or a point marked as valid
/// whose position is not a finite number. An exception thrown by `progress` is passed on.
FillResult fillGaps(const Sequence& recording, const FillOptions& options = {});

}  // namespace datafill
