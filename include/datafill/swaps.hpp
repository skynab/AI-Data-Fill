#pragma once

#include <cstddef>
#include <vector>

#include "datafill/progress.hpp"
#include "datafill/sequence.hpp"

namespace datafill {

/// Two markers that carry each other's names in frames [begin, end).
struct MarkerSwap {
    std::size_t a = 0, b = 0;  ///< a < b
    std::size_t begin = 0, end = 0;

    /// How much better the recording fits with the names exchanged. Higher is surer.
    double confidence = 0;
};

struct SwapConfig {
    double minConfidence = 20;
    Progress progress;  ///< Optional. If it cancels, findSwaps throws Cancelled.
};

/// Looks for stretches in which two markers were given each other's names. The evidence is that
/// both would move more smoothly, and keep their usual distances to other markers, if the names
/// were exchanged. Frames in which only one of the two was seen count too.
///
/// The names used for most of the recording are taken to be right. So a swap that lasts all
/// of it cannot be found, and one that lasts more than half is reported the wrong way round.
///
/// Three markers that change places are found as swaps that follow from each other, so undo
/// them in the order given. Positions are in millimetres.
std::vector<MarkerSwap> findSwaps(const Sequence& recording, const SwapConfig& config = {});

/// Exchanges the names back. Throws std::invalid_argument if a swap does not fit the recording.
void undoSwaps(Sequence& recording, const std::vector<MarkerSwap>& swaps);

}  // namespace datafill
