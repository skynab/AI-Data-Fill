#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "datafill/bones.hpp"

namespace datafill {

/// A BVH file. The values are kept as they are in the file, so writing it back changes only
/// what was changed on purpose.
struct Bvh {
    struct Joint {
        std::string name;
        int parent = -1;
        std::array<double, 3> offset{};
        std::vector<std::size_t> channels;  ///< 0 to 2 for X to Z position, 3 to 5 for X to Z rotation, in file order.
        std::size_t firstValue = 0;         ///< Where its channels start in each frame.
    };

    std::string hierarchy;  ///< The text before MOTION, as read.
    std::vector<Joint> joints;
    double frameSeconds = 0;
    std::size_t frames = 0, valuesPerFrame = 0;
    std::vector<double> values;  ///< frames * valuesPerFrame; angles in degrees.
};

/// Both throw std::runtime_error with a reason. writeBvh will not replace a file.
Bvh readBvh(const std::string& path);
void writeBvh(const Bvh& file, const std::string& path);

/// How many millimetres one unit in the file is: 1, 10 or 1000, whichever makes the skeleton
/// closest to the size of a person. BVH files do not say.
double guessUnitMm(const Bvh& file);

BoneMotion toMotion(const Bvh& file, double unitMm);

/// Puts the rotations of `repair` from `motion` into the file, and the positions of roots.
/// Throws std::invalid_argument if a repaired bone does not have three different rotation
/// channels, or is a root without position channels.
void applyRepair(Bvh& file, const BoneMotion& motion, const BoneRepair& repair, double unitMm);

}  // namespace datafill
