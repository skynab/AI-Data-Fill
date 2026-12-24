#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "datafill/progress.hpp"
#include "datafill/sequence.hpp"

namespace datafill {

/// A unit quaternion.
struct Rotation {
    double w = 1, x = 0, y = 0, z = 0;
};

/// Degrees between two rotations, 0 to 180.
double angleBetween(const Rotation& a, const Rotation& b);

struct Bone {
    std::string name;
    int parent = -1;  ///< Always earlier in the list; -1 for a root.
};

/// Where every bone is relative to its parent in every frame. Positions are in millimetres.
struct BoneMotion {
    float frameRate = 0;
    std::size_t frames = 0;
    std::vector<Bone> bones;
    std::vector<Vec3> positions;      ///< frames * bones: the bone's joint, in its parent's frame.
    std::vector<Rotation> rotations;  ///< frames * bones: relative to the parent.

    std::size_t index(std::size_t frame, std::size_t bone) const { return frame * bones.size() + bone; }
};

/// The same bones relative to the world instead of their parents.
BoneMotion inWorld(const BoneMotion& motion);

enum class RepairMethod {
    slerp,    ///< Turns steadily from the last good frame to the next one.
    smooth,   ///< Also starts and ends at the speed the bone was turning.
    learned,  ///< Also learns from the rest of the recording how the bones turn with the others.
};

struct BoneRepair {
    std::vector<std::size_t> bones;  ///< Those whose own rotation is wrong.
    std::size_t begin = 0, end = 0;  ///< Frames [begin, end) in which it is.
};

/// Replaces the rotations of some bones over some frames, and the position of any that are
/// roots. Nothing else changes: bones keep their lengths, and bones further down the chain
/// keep their rotation relative to their parent, so they move with the repaired ones.
///
/// Throws std::invalid_argument if the repair is empty, does not fit the motion, or leaves no
/// good frame to work from; and Cancelled if `progress` cancels.
BoneMotion repairBones(const BoneMotion& motion, const BoneRepair& repair, RepairMethod method = RepairMethod::learned,
                       const Progress& progress = {});

}  // namespace datafill
