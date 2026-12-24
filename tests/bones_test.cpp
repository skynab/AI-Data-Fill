#include "datafill/bones.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/bvh.hpp"
#include "temp_folder.hpp"

namespace datafill {
namespace {

Rotation turn(double degrees, int axis) {
    const double half = degrees * 3.14159265358979323846 / 360;
    Rotation r{std::cos(half)};
    (axis == 0 ? r.x : axis == 1 ? r.y : r.z) = std::sin(half);
    return r;
}

/// A root with two arms of two bones. Both arms swing together, the right by half as much.
BoneMotion swinging(std::size_t frames = 600) {
    BoneMotion m;
    m.frameRate = 100;
    m.frames = frames;
    m.bones = {{"Root", -1}, {"LeftArm", 0}, {"LeftHand", 1}, {"RightArm", 0}, {"RightHand", 3}};
    for (std::size_t t = 0; t < frames; ++t) {
        const double x = static_cast<double>(t);
        const double swing = 40 * std::sin(x / 17) + 15 * std::sin(x / 7.3);
        m.positions.insert(m.positions.end(), {{static_cast<float>(t), 900, 0}, {200, 0, 0}, {0, -300, 0}, {-200, 0, 0}, {0, -300, 0}});
        m.rotations.insert(m.rotations.end(), {turn(x / 10, 1), turn(swing, 0), turn(swing / 3, 0), turn(swing / 2, 0), turn(swing / 6, 0)});
    }
    return m;
}

double worst(const BoneMotion& a, const BoneMotion& b, std::size_t bone) {
    double most = 0;
    for (std::size_t t = 0; t < a.frames; ++t) most = std::max(most, angleBetween(a.rotations[a.index(t, bone)], b.rotations[b.index(t, bone)]));
    return most;
}

BoneMotion damaged(BoneMotion m, const BoneRepair& repair) {
    for (std::size_t t = repair.begin; t < repair.end; ++t) {
        for (const std::size_t b : repair.bones) {
            m.rotations[m.index(t, b)] = turn(150, 2);
            if (m.bones[b].parent < 0) m.positions[m.index(t, b)] = {0, 0, 0};
        }
    }
    return m;
}

TEST(Bones, WorldPositionsFollowTheChain) {
    BoneMotion m = swinging(1);
    m.rotations[1] = turn(90, 0);  // Turns the arm's -Y to -Z.
    const BoneMotion world = inWorld(m);
    EXPECT_NEAR(world.positions[2].x, 200, 1e-3);
    EXPECT_NEAR(world.positions[2].y, 900, 1e-3);
    EXPECT_NEAR(world.positions[2].z, -300, 1e-3);
    EXPECT_NEAR(angleBetween(turn(170, 0), turn(-170, 0)), 20, 1e-9);
}

TEST(Repair, ChangesOnlyWhatWasAskedForAndNeverUsesIt) {
    const BoneMotion truth = swinging();
    const BoneRepair repair{{0, 2}, 200, 260};
    for (const RepairMethod method : {RepairMethod::slerp, RepairMethod::smooth, RepairMethod::learned}) {
        const BoneMotion fixed = repairBones(truth, repair, method), same = repairBones(damaged(truth, repair), repair, method);
        for (std::size_t t = 0; t < truth.frames; ++t) {
            for (std::size_t b = 0; b < truth.bones.size(); ++b) {
                const std::size_t i = truth.index(t, b);
                ASSERT_EQ(fixed.rotations[i].w, same.rotations[i].w);
                ASSERT_EQ(fixed.positions[i].x, same.positions[i].x);
                if (t >= 200 && t < 260 && (b == 0 || b == 2)) continue;
                ASSERT_EQ(fixed.rotations[i].w, truth.rotations[i].w);
                ASSERT_EQ(fixed.rotations[i].x, truth.rotations[i].x);
                ASSERT_EQ(fixed.positions[i].x, truth.positions[i].x);
            }
        }
    }
}

TEST(Repair, LearnsFromTheOtherArm) {
    const BoneMotion truth = swinging();
    const BoneRepair repair{{1, 2}, 250, 370};
    const BoneMotion bad = damaged(truth, repair);
    EXPECT_GT(worst(truth, repairBones(bad, repair, RepairMethod::smooth), 1), 20);
    const BoneMotion learned = repairBones(bad, repair);
    EXPECT_LT(worst(truth, learned, 1), 3);
    EXPECT_LT(worst(truth, learned, 2), 3);
}

TEST(Repair, JoinsUpWithoutAPop) {
    const BoneMotion truth = swinging();
    const BoneRepair repair{{1}, 250, 370};
    const auto step = [&](const BoneMotion& m, std::size_t t) { return angleBetween(m.rotations[m.index(t, 1)], m.rotations[m.index(t + 1, 1)]); };
    double usual = 0;
    for (std::size_t t = 0; t + 1 < truth.frames; ++t) usual = std::max(usual, step(truth, t));
    const BoneMotion fixed = repairBones(damaged(truth, repair), repair);
    for (std::size_t t = 245; t < 375; ++t) EXPECT_LT(step(fixed, t), usual * 1.2) << t;
}

TEST(Repair, WorksAtTheEndsAndInShortRecordings) {
    const BoneMotion truth = swinging();
    for (const BoneRepair& repair : {BoneRepair{{1}, 0, 20}, BoneRepair{{1}, 580, 600}}) {
        EXPECT_LT(worst(truth, repairBones(damaged(truth, repair), repair), 1), 30);
    }
    for (const std::size_t frames : {2, 3, 8, 12}) {
        for (std::size_t begin = 0; begin < frames; ++begin) {
            const BoneMotion m = repairBones(swinging(frames), {{0, 1, 2, 3, 4}, begin, begin == 0 ? 1 : frames});
            for (const Rotation& r : m.rotations) ASSERT_NEAR(r.w * r.w + r.x * r.x + r.y * r.y + r.z * r.z, 1, 1e-9);
        }
    }
}

TEST(Repair, CopesWithBonesThatTurnRightRound) {
    BoneMotion truth = swinging();
    for (std::size_t t = 0; t < truth.frames; ++t) truth.rotations[truth.index(t, 1)] = turn(static_cast<double>(t) * 3, 0);
    const BoneRepair repair{{1}, 250, 270};
    EXPECT_LT(worst(truth, repairBones(damaged(truth, repair), repair), 1), 1);
}

TEST(Repair, RejectsWhatItCannotDoAndCanBeCancelled) {
    const BoneMotion m = swinging();
    EXPECT_THROW(repairBones(m, {{}, 1, 2}), std::invalid_argument);
    EXPECT_THROW(repairBones(m, {{9}, 1, 2}), std::invalid_argument);
    EXPECT_THROW(repairBones(m, {{1}, 2, 2}), std::invalid_argument);
    EXPECT_THROW(repairBones(m, {{1}, 0, 600}), std::invalid_argument);
    EXPECT_THROW(repairBones(m, {{1}, 1, 601}), std::invalid_argument);
    EXPECT_THROW(repairBones(m, {{1}, 100, 120}, RepairMethod::learned, [](double) { return false; }), Cancelled);
}

std::string bvhText(const std::string& order) {
    return "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 6 Xposition Yposition Zposition " + order +
           "\n  JOINT Left Leg\n  {\n    OFFSET 0.1 -0.45 0\n    CHANNELS 3 " + order +
           "\n    End Site\n    {\n      OFFSET 0 -0.45 0\n    }\n  }\n}\n";
}

std::string write(const TempFolder& folder, const std::string& name, const std::string& text) {
    const std::string path = (folder.path / name).string();
    std::ofstream(path, std::ios::binary) << text;
    return path;
}

TEST(BvhFile, RoundTripsEveryRotationOrder) {
    const TempFolder folder;
    int n = 0;
    for (const std::string order : {"Xrotation Yrotation Zrotation", "Xrotation Zrotation Yrotation", "Yrotation Xrotation Zrotation",
                                    "Yrotation Zrotation Xrotation", "Zrotation Xrotation Yrotation", "Zrotation Yrotation Xrotation"}) {
        // The last two frames have the middle angle at a right angle, where the others are not unique.
        const std::string path = write(folder, "in" + std::to_string(n++) + ".bvh", bvhText(order) +
            "MOTION\r\nFrames: 6\r\nFrame Time: 0.01\r\n0 1 0 10 20 30 5 5 5\r\n0 1 0 -170 60 175 1 2 3\r\n"
            "0 1 0 -190 65 185 350 2 3\n0 1 0 400 -80 20 1 100 3\n0 1 0 40 90 20 7 -90 3\n0 1 0 41 -90 21 7 90 3\n");
        Bvh file = readBvh(path);
        ASSERT_EQ(file.joints.size(), 2u);
        EXPECT_EQ(file.joints[1].name, "Left Leg");
        EXPECT_EQ(guessUnitMm(file), 1000);
        const BoneMotion motion = toMotion(file, 1000);
        const std::vector<double> before = file.values;
        applyRepair(file, motion, {{0, 1}, 0, 6}, 1000);
        const BoneMotion again = toMotion(file, 1000);
        for (std::size_t i = 0; i < motion.rotations.size(); ++i) {
            EXPECT_LT(angleBetween(motion.rotations[i], again.rotations[i]), 1e-4) << order << " " << i;
        }
        // Angles follow on from the frame before instead of jumping by a whole turn.
        EXPECT_NEAR(file.values[2 * 9 + 3], file.values[1 * 9 + 3] - 20, 1e-6);
        const std::string out = (folder.path / ("out" + std::to_string(n) + ".bvh")).string();
        writeBvh(file, out);
        const Bvh back = readBvh(out);
        EXPECT_EQ(back.values, file.values);
        EXPECT_EQ(back.hierarchy, file.hierarchy);
        EXPECT_EQ(back.frameSeconds, 0.01);
        EXPECT_THROW(writeBvh(file, out), std::runtime_error);
    }
}

TEST(BvhFile, ReadsAxesTheUsualWay) {
    const TempFolder folder;
    const Bvh file = readBvh(write(folder, "a.bvh", bvhText("Zrotation Xrotation Yrotation") +
                                                        "MOTION\nFrames: 1\nFrame Time: 0.01\n0 1 0 90 0 90 0 0 0\n"));
    const BoneMotion world = inWorld(toMotion(file, 1000));
    // The leg's offset (100, -450, 0) is turned about Y first and Z second: to (0, -450, -100), then (450, 0, -100).
    EXPECT_NEAR(world.positions[1].x, 450, 1e-2);
    EXPECT_NEAR(world.positions[1].y, 1000, 1e-2);
    EXPECT_NEAR(world.positions[1].z, -100, 1e-2);
}

TEST(BvhFile, ExplainsBadFiles) {
    const TempFolder folder;
    const std::string good = bvhText("Zrotation Xrotation Yrotation"), motion = "MOTION\nFrames: 1\nFrame Time: 0.01\n";
    int n = 0;
    const std::string values = "0 1 0 90 0 90 0 0 0";
    for (const std::string& text : std::vector<std::string>{
             "", "HIERARCHY", "MOTION", good, good + motion, good + motion + "0 1 0 90 0 90 0 0", good + motion + values + " 7",
             good + motion + "0 1 0 90 0 90 0 0 x", good + motion + "0 1 0 90 0 90 0 0 nan", "HIERARCHY } MOTION",
             "HIERARCHY JOINT a\n{ } MOTION", good + "MOTION\nFrames: 99999999\nFrame Time: 0.01\n" + values,
             good + "MOTION\nFrames: -1\nFrame Time: 0.01\n", good + "MOTION\nFrames: 1\nFrame Time: 0\n" + values,
             bvhText("Zrotation Xrotation Wrotation") + motion + values}) {
        EXPECT_THROW(readBvh(write(folder, std::to_string(n++), text)), std::runtime_error) << text;
    }
    EXPECT_THROW(readBvh((folder.path / "none").string()), std::runtime_error);
}

}  // namespace
}  // namespace datafill
