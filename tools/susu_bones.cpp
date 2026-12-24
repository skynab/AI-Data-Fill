// Turns the marker recordings of the public SUSU dataset into bone motion, to test bone
// repair on people moving. A rough solve: good enough to test on, not to measure with.

#include <Eigen/Dense>

#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/alignment.hpp"
#include "../src/rotations.hpp"
#include "datafill/baselines.hpp"
#include "datafill/bvh.hpp"
#include "datafill/csv.hpp"
#include "datafill/dataset.hpp"
#include "options.hpp"

namespace {

using namespace datafill;
using Eigen::Quaterniond;
using Eigen::Vector3d;

constexpr const char* kUsage =
    "Usage: datafill_susu_bones --data DIR --out DIR [options]\n"
    "Writes a BVH file in millimetres for each recording of the split.\n"
    "  --split NAME    training, validation or test (default validation)\n";

struct Part {
    const char* name;
    int parent;
    std::vector<const char*> markers;  ///< Those that move with the bone.
    std::vector<const char*> joint;    ///< The joint is in the middle of these...
    double below = 0;                  ///< ...and this much lower, mm, in the first pose.
};

const std::vector<Part>& body() {
    static const std::vector<Part> parts = [] {
        std::vector<Part> p{
            {"Hips", -1, {"WaistLFront", "WaistRFront", "WaistLBack", "WaistRBack", "WaistLSide", "WaistRSide"},
             {"WaistLFront", "WaistRFront", "WaistLBack", "WaistRBack"}},
            {"Chest", 0, {"C7", "T10", "STRN", "CLAV"}, {"T10", "STRN"}, 60},
            {"Head", 1, {"HeadTop", "LHeadFront", "LHeadBack", "RHeadFront", "RHeadBack"}, {"C7", "CLAV"}, -40},
        };
        static const std::array<std::array<const char*, 21>, 2> side{{
            {"LeftArm", "LeftForeArm", "LeftHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "LShoulderFront", "LShoulderBack", "LUArmHigh",
             "LElbow", "LElbowIn", "LForearm", "LWristIn", "LWristOut", "LHandIn", "LHandOut", "LThigh", "LKnee", "LKneeIn", "LShin", "LAnkleOut"},
            {"RightArm", "RightForeArm", "RightHand", "RightUpLeg", "RightLeg", "RightFoot", "RShoulderFront", "RShoulderBack", "RUArmHigh",
             "RElbow", "RElbowIn", "RForearm", "RWristIn", "RWristOut", "RHandIn", "RHandOut", "RThigh", "RKnee", "RKneeIn", "RShin", "RAnkleOut"},
        }};
        static const std::array<std::array<const char*, 6>, 2> low{{{"LHeel", "LMT5", "LMT1", "LToe", "WaistLFront", "WaistLBack"},
                                                                    {"RHeel", "RMT5", "RMT1", "RToe", "WaistRFront", "WaistRBack"}}};
        for (std::size_t s = 0; s < 2; ++s) {
            const auto& n = side[s];
            const auto& f = low[s];
            const int arm = static_cast<int>(p.size());
            p.push_back({n[0], 1, {n[8], n[9], n[10]}, {n[6], n[7]}, 30});
            p.push_back({n[1], arm, {n[11], n[12], n[13]}, {n[9], n[10]}});
            p.push_back({n[2], arm + 1, {n[12], n[13], n[14], n[15]}, {n[12], n[13]}});
            p.push_back({n[3], 0, {n[16], n[17], n[18]}, {f[4], f[5]}, 90});
            p.push_back({n[4], arm + 3, {n[17], n[18], n[19], n[20]}, {n[17], n[18]}});
            p.push_back({n[5], arm + 4, {n[20], f[0], f[1], f[2], f[3]}, {n[20]}});
        }
        return p;
    }();
    return parts;
}

/// Empty if a marker is never measured.
std::optional<Bvh> solve(const Sequence& recording) {
    const Sequence points = CubicFiller().fill(recording);  // Very few points are missing.
    std::map<std::string, std::size_t> place;
    for (std::size_t m = 0; m < points.markerNames.size(); ++m) place[points.markerNames[m]] = m;
    const auto at = [&](std::size_t t, const char* name) { return toEigen(points.point(t, place.at(name))); };
    for (const Part& part : body()) {
        for (const char* name : part.markers) {
            if (!points.valid(0, place.at(name))) return std::nullopt;
        }
        for (const char* name : part.joint) {
            if (!points.valid(0, place.at(name))) return std::nullopt;
        }
    }
    // The first frame is the rest pose, with every bone unturned.
    std::vector<Vector3d> joints;
    for (const Part& part : body()) {
        Vector3d sum = Vector3d::Zero();
        for (const char* name : part.joint) sum += at(0, name);
        joints.push_back(sum / static_cast<double>(part.joint.size()) - Vector3d(0, part.below, 0));
    }
    Bvh file;
    std::vector<std::vector<int>> children(body().size());
    for (std::size_t b = 0; b < body().size(); ++b) {
        const int parent = body()[b].parent;
        if (parent >= 0) children[static_cast<std::size_t>(parent)].push_back(static_cast<int>(b));
    }
    std::string text = "HIERARCHY\n";
    const auto write = [&](const auto& self, std::size_t b, int parent, const std::string& indent) -> void {
        const Vector3d offset = parent < 0 ? Vector3d::Zero().eval() : (joints[b] - joints[static_cast<std::size_t>(body()[b].parent)]).eval();
        Bvh::Joint joint{body()[b].name, parent, {offset.x(), offset.y(), offset.z()}, {}, file.valuesPerFrame};
        joint.channels = parent < 0 ? std::vector<std::size_t>{0, 1, 2, 5, 3, 4} : std::vector<std::size_t>{5, 3, 4};
        file.valuesPerFrame += joint.channels.size();
        const int own = static_cast<int>(file.joints.size());
        file.joints.push_back(joint);
        text += indent + (parent < 0 ? "ROOT " : "JOINT ") + joint.name + "\n" + indent + "{\n" + indent + "  OFFSET " +
                std::to_string(offset.x()) + " " + std::to_string(offset.y()) + " " + std::to_string(offset.z()) + "\n" + indent +
                (parent < 0 ? "  CHANNELS 6 Xposition Yposition Zposition" : "  CHANNELS 3") + " Zrotation Xrotation Yrotation\n";
        for (const int child : children[b]) self(self, static_cast<std::size_t>(child), own, indent + "  ");
        if (children[b].empty()) text += indent + "  End Site\n" + indent + "  {\n" + indent + "    OFFSET 0 -100 0\n" + indent + "  }\n";
        text += indent + "}\n";
    };
    write(write, 0, -1, "");
    file.hierarchy = text;
    file.frames = points.frames();
    file.frameSeconds = 1 / static_cast<double>(points.frameRate());
    file.values.assign(file.frames * file.valuesPerFrame, 0);

    BoneMotion motion = toMotion(file, 1);
    BoneRepair everything;
    everything.end = file.frames;
    for (std::size_t b = 0; b < file.joints.size(); ++b) everything.bones.push_back(b);
    for (std::size_t t = 0; t < file.frames; ++t) {
        std::vector<Quaterniond> turned;
        for (std::size_t b = 0; b < file.joints.size(); ++b) {
            std::size_t own = 0;
            while (file.joints[b].name != body()[own].name) ++own;
            const auto& markers = body()[own].markers;
            Vector3d from = Vector3d::Zero(), to = from;
            for (const char* name : markers) {
                from += at(0, name) / static_cast<double>(markers.size());
                to += at(t, name) / static_cast<double>(markers.size());
            }
            Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
            for (const char* name : markers) covariance += (at(0, name) - from) * (at(t, name) - to).transpose();
            const Quaterniond world(bestRotation(covariance, 1));
            turned.push_back(world);
            const std::size_t i = motion.index(t, b);
            const int parent = file.joints[b].parent;
            motion.rotations[i] = fromEigen(parent < 0 ? world : turned[static_cast<std::size_t>(parent)].conjugate() * world);
            if (parent < 0) motion.positions[i] = fromEigen(Vector3d(to + world * (joints[0] - from)));
        }
    }
    applyRepair(file, motion, everything, 1);
    return file;
}

int run(int argc, char** argv) {
    std::string data, out;
    Split split = Split::validation;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--data") data = value;
        else if (option == "--out") out = value;
        else if (option == "--split") split = parseSplit(value);
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (data.empty() || out.empty()) throw std::invalid_argument("--data and --out are required");
    const Splits splits = readSplits(data);
    std::size_t written = 0, skipped = 0;
    for (const RecordingFile& recording : findRecordings(data)) {
        const auto found = splits.find(recording.group);
        if (found == splits.end() || found->second != split) continue;
        const std::optional<Bvh> file = solve(readCsv(recording.path.string()));
        if (!file) {
            ++skipped;
            continue;
        }
        const std::filesystem::path folder = std::filesystem::path(out) / recording.group;
        std::filesystem::create_directories(folder);
        writeBvh(*file, (folder / recording.path.stem()).string() + ".bvh");
        ++written;
    }
    std::printf("wrote %zu files; skipped %zu that lack a marker\n", written, skipped);
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
