#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "datafill/sequence.hpp"

namespace datafill {

struct C3dOptions {
    /// The file's upward axis: x, y, z, -x, -y or -z. Empty uses the one the file records
    /// (POINT:Y_SCREEN), and a file that does not record one is then an error: guessing
    /// wrong would lay the body on its side.
    std::string up;
};

struct C3dRecording {
    /// Converted to millimetres and Y up.
    Sequence sequence;

    /// Points with a residual of exactly 0, in a file where others are above 0. By C3D
    /// convention these were interpolated or computed, not measured, so the recording was
    /// probably gap-filled already. They are kept. Not every program follows the convention.
    std::size_t likelyFilled = 0;

    /// Anything assumed or changed that the user should know about.
    std::vector<std::string> notes;
};

/// Reads the markers of a C3D file, in any of its number formats. Analog data is ignored,
/// and so are the angles, forces and other results some programs store as if they were markers.
///
/// A point is missing if its residual is negative, a coordinate is not finite, or it is at
/// exactly (0, 0, 0), which some programs write instead. If the names have one subject prefix
/// ("Anna:LASI"), it is removed, so that recordings of different people have the same names.
///
/// Throws std::runtime_error naming the file if it is damaged, cut short or not C3D, and
/// std::invalid_argument for a bad option.
C3dRecording readC3d(const std::filesystem::path& path, const C3dOptions& options = {});

}  // namespace datafill
