// Finds markers that were given each other's names, and exchanges them back.

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/csv.hpp"
#include "datafill/dataset.hpp"
#include "datafill/swaps.hpp"
#include "datafill/viewer.hpp"
#include "options.hpp"

namespace {

using namespace datafill;

constexpr const char* kUsage =
    "Usage: datafill_swaps --in FILE [options]\n"
    "Lists stretches in which two markers seem to carry each other's names. Look at them\n"
    "before trusting them. The names used for most of a recording are taken to be right.\n"
    "  --in FILE       recording to check, or a folder to check every recording below it\n"
    "  --out FILE      write the recording with the names exchanged back; must not exist yet\n"
    "  --view FILE     write a web page that shows the corrected stretches in 3D\n"
    "  --confidence F  report swaps at least this sure (default 20)\n";

std::string nameOf(const Sequence& s, std::size_t m) { return s.markerNames.empty() ? "marker" + std::to_string(m + 1) : s.markerNames[m]; }

void print(const Sequence& s, const std::vector<MarkerSwap>& swaps) {
    for (const MarkerSwap& swap : swaps) {
        std::printf("  %s and %s, frames %zu to %zu of %zu, confidence %.0f\n", nameOf(s, swap.a).c_str(), nameOf(s, swap.b).c_str(),
                    swap.begin, swap.end - 1, s.frames(), swap.confidence);
    }
}

int run(int argc, char** argv) {
    std::string in, out, view;
    SwapConfig config;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--in") in = value;
        else if (option == "--out") out = value;
        else if (option == "--view") view = value;
        else if (option == "--confidence") config.minConfidence = parseReal(option, value);
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (in.empty()) throw std::invalid_argument("--in is required");
    if (std::filesystem::is_directory(in)) {
        if (!out.empty() || !view.empty()) throw std::invalid_argument("--out and --view need a single recording");
        std::size_t files = 0, affected = 0, total = 0;
        for (const RecordingFile& file : findRecordings(in)) {
            const Sequence recording = readCsv(file.path.string());
            const std::vector<MarkerSwap> swaps = findSwaps(recording, config);
            ++files;
            if (swaps.empty()) continue;
            ++affected;
            total += swaps.size();
            std::printf("%s\n", file.path.string().c_str());
            print(recording, swaps);
            std::fflush(stdout);
        }
        std::printf("%zu swaps in %zu of %zu recordings\n", total, affected, files);
        return 0;
    }
    for (const std::string& path : {out, view}) {
        if (!path.empty() && std::filesystem::exists(path)) throw std::runtime_error(path + " already exists");
    }

    const Sequence recording = readCsv(in);
    const std::vector<MarkerSwap> swaps = findSwaps(recording, config);
    std::printf("%zu swaps found\n", swaps.size());
    print(recording, swaps);
    Sequence fixed = recording;
    undoSwaps(fixed, swaps);
    if (!out.empty()) {
        writeCsv(fixed, out);
        std::printf("wrote %s\n", out.c_str());
    }
    if (!view.empty()) {
        Sequence before = fixed;  // Show the corrected stretches as if they had been filled.
        for (const MarkerSwap& swap : swaps) {
            for (std::size_t t = swap.begin; t < swap.end; ++t) {
                before.setMissing(t, swap.a);
                before.setMissing(t, swap.b);
            }
        }
        ViewerOptions options;
        options.title = std::filesystem::path(in).filename().string() + ", names corrected";
        const std::string page = viewerPage(before, fixed, options);
        std::ofstream stream(view, std::ios::binary);
        stream.write(page.data(), static_cast<std::streamsize>(page.size()));
        stream.close();
        if (!stream) throw std::runtime_error("cannot write " + view);
        std::printf("wrote %s, with the corrected stretches shown as filled\n", view.c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
