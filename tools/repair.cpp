// Replaces a bad stretch of bone data in a BVH file.

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/bones.hpp"
#include "datafill/bvh.hpp"
#include "datafill/viewer.hpp"
#include "options.hpp"

namespace {

using namespace datafill;

constexpr const char* kUsage =
    "Usage: datafill_repair --in FILE.bvh --out FILE.bvh --from N --to N --bones A,B [options]\n"
    "Replaces the rotation of some bones over some frames. All other values stay the same.\n"
    "Bones further down the chain keep their rotation relative to their parent, so they move\n"
    "with the repaired ones.\n"
    "  --in FILE       file to repair\n"
    "  --out FILE      where to write the result; must not exist yet\n"
    "  --bones A,B     bones to repair, by name\n"
    "  --chain A,B     bones to repair along with every bone below them, such as a whole arm.\n"
    "                  Use this when markers were swapped\n"
    "  --from N        first bad frame, counting from 0\n"
    "  --to N          last bad frame\n"
    "  --method NAME   slerp, smooth or learned (default learned)\n"
    "  --view FILE     also write a web page that shows the repair in 3D\n"
    "To list the bones in a file, give only --in.\n";

/// The joints as markers.
Sequence asPoints(const BoneMotion& motion) {
    const BoneMotion world = inWorld(motion);
    Sequence points(motion.frames, motion.bones.size(), motion.frameRate);
    for (std::size_t b = 0; b < motion.bones.size(); ++b) points.markerNames.push_back(motion.bones[b].name);
    for (std::size_t t = 0; t < motion.frames; ++t) {
        for (std::size_t b = 0; b < motion.bones.size(); ++b) points.setPoint(t, b, world.positions[world.index(t, b)]);
    }
    return points;
}

int run(int argc, char** argv) {
    std::string in, out, view, method = "learned";
    std::vector<std::string> bones, chains;
    std::optional<std::size_t> from, to;
    const auto split = [](const std::string& text, std::vector<std::string>& names) {
        std::istringstream words(text);
        for (std::string name; std::getline(words, name, ',');) names.push_back(name);
    };
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--in") in = value;
        else if (option == "--out") out = value;
        else if (option == "--bones") split(value, bones);
        else if (option == "--chain") split(value, chains);
        else if (option == "--from") from = parseInteger<std::size_t>(option, value);
        else if (option == "--to") to = parseInteger<std::size_t>(option, value);
        else if (option == "--method") method = value;
        else if (option == "--view") view = value;
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (in.empty()) throw std::invalid_argument("--in is required");
    Bvh file = readBvh(in);
    if (out.empty() && bones.empty() && chains.empty() && !from && !to && view.empty()) {
        std::printf("%zu frames at %.4g fps\n", file.frames, 1 / file.frameSeconds);
        std::vector<int> depth;
        for (const Bvh::Joint& joint : file.joints) {
            depth.push_back(joint.parent < 0 ? 0 : depth[static_cast<std::size_t>(joint.parent)] + 1);
            std::printf("%*s%s\n", depth.back() * 2, "", joint.name.c_str());
        }
        return 0;
    }
    if (out.empty() || !from || !to || (bones.empty() && chains.empty())) {
        throw std::invalid_argument("--out, --from, --to and --bones or --chain are required");
    }
    if (*to < *from || *to >= file.frames) {
        throw std::invalid_argument("--from and --to must be in order, and at most " + std::to_string(file.frames - 1));
    }
    for (const std::string& path : {out, view}) {
        if (!path.empty() && std::filesystem::exists(path)) throw std::runtime_error(path + " already exists");
    }

    std::vector<bool> chosen(file.joints.size(), false);
    const auto find = [&](const std::string& name) {
        for (std::size_t b = 0; b < file.joints.size(); ++b) {
            if (file.joints[b].name == name) return b;
        }
        throw std::invalid_argument("there is no bone called " + name);
    };
    for (const std::string& name : chains) chosen[find(name)] = true;
    for (std::size_t b = 0; b < chosen.size(); ++b) {
        const int parent = file.joints[b].parent;
        if (parent >= 0 && chosen[static_cast<std::size_t>(parent)]) chosen[b] = true;
    }
    for (const std::string& name : bones) chosen[find(name)] = true;
    BoneRepair repair;
    repair.begin = *from;
    repair.end = *to + 1;
    for (std::size_t b = 0; b < chosen.size(); ++b) {
        if (chosen[b]) repair.bones.push_back(b);
    }
    RepairMethod how = RepairMethod::learned;
    if (method == "slerp") how = RepairMethod::slerp;
    else if (method == "smooth") how = RepairMethod::smooth;
    else if (method != "learned") throw std::invalid_argument("unknown method " + method);

    const double unit = guessUnitMm(file);
    const BoneMotion repaired = repairBones(toMotion(file, unit), repair, how);
    applyRepair(file, repaired, repair, unit);
    writeBvh(file, out);
    std::printf("repaired %zu bones over %zu frames\n", repair.bones.size(), repair.end - repair.begin);

    if (!view.empty()) {
        // Show the joints that the repair can move as filled.
        const Sequence after = asPoints(repaired);
        Sequence before = after;
        for (std::size_t b = 0; b < chosen.size(); ++b) {
            const int parent = file.joints[b].parent;
            const bool moves = parent < 0 ? chosen[b] : chosen[static_cast<std::size_t>(parent)];
            if (parent >= 0 && moves) chosen[b] = true;
            for (std::size_t t = repair.begin; moves && t < repair.end; ++t) before.setMissing(t, b);
        }
        ViewerOptions options;
        options.title = std::filesystem::path(out).filename().string();
        const std::string page = viewerPage(before, after, options);
        std::ofstream stream(view, std::ios::binary);
        stream.write(page.data(), static_cast<std::streamsize>(page.size()));
        stream.close();
        if (!stream) throw std::runtime_error("cannot write " + view);
        std::printf("wrote %s\n", view.c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
