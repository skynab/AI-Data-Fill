#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "datafill/sequence.hpp"

namespace datafill {

/// Used by the viewer page too: do not renumber.
enum class PointState : std::uint8_t { missing = 0, measured = 1, filled = 2 };

/// A run of frames [begin, end) that were missing in the raw recording and are all in the
/// same state now: either filled or still missing.
struct FilledRun {
    std::size_t marker = 0, begin = 0, end = 0;
    PointState state = PointState::missing;
};

struct FillComparison {
    std::vector<PointState> states;  ///< frames * markers, in the same order as Sequence.
    std::vector<FilledRun> runs;     ///< By first frame, then marker.
    std::size_t filled = 0, stillMissing = 0;

    /// Measured points that the filled recording moved or lost. Always 0 for a correct fill.
    std::size_t changed = 0;
};

/// Throws std::invalid_argument if the recordings differ in length, markers or frame rate.
FillComparison compareFill(const Sequence& raw, const Sequence& filled);

struct ViewerOptions {
    std::string title;
    std::size_t start = 0;   ///< First frame to include.
    std::size_t frames = 0;  ///< How many to include; 0 for all that follow.

    /// The true positions, if they are known: must match the recordings in length, markers
    /// and frame rate. Points it lacks have no error shown.
    const Sequence* truth = nullptr;
};

/// A web page showing which points were filled, in 3D. It holds all its own data and code,
/// and uses nothing from the network. Changed measured points are counted, and fills are
/// checked, over the whole recording even if only part of it is shown.
std::string viewerPage(const Sequence& raw, const Sequence& filled, const ViewerOptions& options);

}  // namespace datafill
