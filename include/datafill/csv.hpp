#pragma once

#include <filesystem>
#include <string>

#include "datafill/sequence.hpp"

namespace datafill {

// The project's own recording format:
//
//     # frame_rate,120
//     # segments,0,0            (optional: one per marker)
//     frame,Hip1.x,Hip1.y,Hip1.z,Hip2.x,Hip2.y,Hip2.z
//     0,1.5,900,3,,,
//     1,1.6,901,3,10,905,-2
//
// Positions are in millimetres, Y up. Frames count up from 0. A missing point has three
// empty (or "nan") cells; a point with only some coordinates is an error.

/// Throws std::runtime_error naming the file and line if the file is not valid.
Sequence readCsv(const std::filesystem::path& path);

/// Reading the file back gives exactly the same sequence. Unnamed markers become
/// "marker1", "marker2" and so on. Replaces any existing file.
void writeCsv(const Sequence& sequence, const std::filesystem::path& path);

}  // namespace datafill
