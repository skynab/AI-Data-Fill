// Scores bone repair on BVH files by damaging good motion and repairing it.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/bones.hpp"
#include "datafill/bvh.hpp"
#include "datafill/random.hpp"
#include "options.hpp"

namespace {

using namespace datafill;

constexpr const char* kUsage =
    "Usage: datafill_bone_eval --data DIR [options]\n"
    "Replaces the rotation of some bones with nonsense for a while, repairs them, and compares\n"
    "the result with the original.\n"
    "  --data DIR      BVH files of good motion, in any subfolders\n"
    "  --unit F        millimetres per unit in the files (default: guess)\n"
    "  --repairs N     repairs for each row of the table (default 200)\n"
    "  --seed N        seed for where the damage goes (default 1)\n";

struct Score {
    double degrees = 0, mm = 0;
    std::size_t samples = 0, points = 0, jumps = 0;
};

/// Points that show how far off the bones look: 100 mm out from each joint, along each axis.
std::array<Vec3, 3> tips(const BoneMotion& world, std::size_t i) {
    const Rotation& r = world.rotations[i];
    const Vec3 p = world.positions[i];
    const auto f = [](double v) { return static_cast<float>(100 * v); };
    return {p + Vec3{f(1 - 2 * (r.y * r.y + r.z * r.z)), f(2 * (r.x * r.y + r.w * r.z)), f(2 * (r.x * r.z - r.w * r.y))},
            p + Vec3{f(2 * (r.x * r.y - r.w * r.z)), f(1 - 2 * (r.x * r.x + r.z * r.z)), f(2 * (r.y * r.z + r.w * r.x))},
            p + Vec3{f(2 * (r.x * r.z + r.w * r.y)), f(2 * (r.y * r.z - r.w * r.x)), f(1 - 2 * (r.x * r.x + r.y * r.y))}};
}

void score(const BoneMotion& truth, const BoneMotion& worldTruth, const BoneMotion& repaired, const BoneRepair& repair, Score& total) {
    const BoneMotion world = inWorld(repaired);
    const std::size_t count = truth.bones.size();
    std::vector<bool> moved(count, false);
    for (const std::size_t b : repair.bones) moved[b] = true;
    for (std::size_t b = 0; b < count; ++b) {
        const int parent = truth.bones[b].parent;
        if (parent >= 0 && moved[static_cast<std::size_t>(parent)]) moved[b] = true;
    }
    for (std::size_t t = repair.begin; t < repair.end; ++t) {
        for (const std::size_t b : repair.bones) {
            total.degrees += angleBetween(truth.rotations[truth.index(t, b)], repaired.rotations[truth.index(t, b)]);
            ++total.samples;
        }
    }
    const auto off = [&](std::size_t t, std::size_t b) {
        return tips(world, world.index(t, b))[1] - tips(worldTruth, world.index(t, b))[1];
    };
    for (std::size_t b = 0; b < count; ++b) {
        if (!moved[b]) continue;
        for (std::size_t t = repair.begin; t < repair.end; ++t) {
            const auto a = tips(world, world.index(t, b)), c = tips(worldTruth, world.index(t, b));
            for (std::size_t k = 0; k < 3; ++k) total.mm += length(a[k] - c[k]) / 3;
            ++total.points;
            if (t > 0 && t + 1 < truth.frames) total.jumps += length((off(t + 1, b) - off(t, b)) - (off(t, b) - off(t - 1, b))) > 20;
        }
    }
}

int run(int argc, char** argv) {
    std::string data;
    double unit = 0;
    std::size_t repairs = 200;
    std::uint64_t seed = 1;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--data") data = value;
        else if (option == "--unit") unit = parseReal(option, value);
        else if (option == "--repairs") repairs = parseInteger<std::size_t>(option, value);
        else if (option == "--seed") seed = parseInteger<std::uint64_t>(option, value);
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (data.empty()) throw std::invalid_argument("--data is required");
    std::vector<BoneMotion> motions;
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(data)) {
        if (entry.path().extension() == ".bvh") paths.push_back(entry.path());
    }
    std::sort(paths.begin(), paths.end());
    for (const auto& path : paths) {
        const Bvh file = readBvh(path.string());
        motions.push_back(toMotion(file, unit > 0 ? unit : guessUnitMm(file)));
    }
    if (motions.empty()) throw std::runtime_error("no BVH files in " + data);

    constexpr std::array<const char*, 3> kWhat{"one bone", "bone and all below it", "root"};
    constexpr std::array<RepairMethod, 3> kMethods{RepairMethod::slerp, RepairMethod::smooth, RepairMethod::learned};
    std::printf("Mean error over the repaired frames. Position is taken 100 mm out from each bone affected.\n"
                "\"Moving\" is the repairs where the bones turned 10 degrees or more on average.\n\n"
                "%-22s %6s %6s | %-24s | %-24s | %-24s | %s\n%36s | %7s %7s %7s  | %7s %7s %7s  | %7s %7s %7s  |\n",
                "", "frames", "", "degrees", "mm", "mm, moving", "jumps over 20 mm", "", "slerp", "smooth", "learned", "slerp",
                "smooth", "learned", "slerp", "smooth", "learned");
    for (std::size_t what = 0; what < kWhat.size(); ++what) {
        for (const std::size_t span : {5, 15, 30, 60, 120}) {
            std::vector<const BoneMotion*> usable;
            for (const BoneMotion& m : motions) {
                if (m.frames >= 2 * span + 40) usable.push_back(&m);
            }
            if (usable.empty()) continue;
            std::array<Score, 3> all{}, moving{};
            std::size_t movingCount = 0;
            for (std::size_t n = 0; n < repairs; ++n) {
                Random random(deriveSeed(deriveSeed(seed, what * 1000 + span), n));
                const BoneMotion& truth = *usable[random.integer(0, usable.size() - 1)];
                BoneRepair repair;
                repair.begin = random.integer(10, truth.frames - span - 10);
                repair.end = repair.begin + span;
                std::vector<bool> chosen(truth.bones.size(), false);
                std::size_t top = 0;
                while (what < 2 && truth.bones[top].parent < 0) top = random.integer(0, truth.bones.size() - 1);
                chosen[top] = true;
                for (std::size_t b = top + 1; what == 1 && b < chosen.size(); ++b) {
                    const int parent = truth.bones[b].parent;
                    if (parent >= 0 && chosen[static_cast<std::size_t>(parent)]) chosen[b] = true;
                }
                for (std::size_t b = 0; b < chosen.size(); ++b) {
                    if (chosen[b]) repair.bones.push_back(b);
                }
                BoneMotion damaged = truth;
                double turned = 0;
                for (const std::size_t b : repair.bones) {
                    double most = 0;
                    const Rotation nonsense{std::cos(random.uniform(1, 2)), std::sin(1.5), 0, 0};
                    for (std::size_t t = repair.begin; t < repair.end; ++t) {
                        const std::size_t i = truth.index(t, b);
                        most = std::max(most, angleBetween(truth.rotations[truth.index(repair.begin - 1, b)], truth.rotations[i]));
                        damaged.rotations[i] = nonsense;
                        if (truth.bones[b].parent < 0) damaged.positions[i] = {0, 0, 0};
                    }
                    turned += most / static_cast<double>(repair.bones.size());
                }
                const BoneMotion world = inWorld(truth);
                movingCount += turned >= 10;
                for (std::size_t k = 0; k < kMethods.size(); ++k) {
                    const BoneMotion repaired = repairBones(damaged, repair, kMethods[k]);
                    score(truth, world, repaired, repair, all[k]);
                    if (turned >= 10) score(truth, world, repaired, repair, moving[k]);
                }
            }
            std::printf("%-22s %6zu        |", kWhat[what], span);
            for (const Score& s : all) std::printf(" %7.2f", s.degrees / static_cast<double>(std::max<std::size_t>(1, s.samples)));
            std::printf("  |");
            for (const Score& s : all) std::printf(" %7.2f", s.mm / static_cast<double>(std::max<std::size_t>(1, s.points)));
            std::printf("  |");
            for (const Score& s : moving) std::printf(" %7.2f", s.mm / static_cast<double>(std::max<std::size_t>(1, s.points)));
            std::printf("  | %zu %zu %zu  (%zu moving)\n", all[0].jumps, all[1].jumps, all[2].jumps, movingCount);
            std::fflush(stdout);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
