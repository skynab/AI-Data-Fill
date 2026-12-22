// Writes a web page that shows, in 3D, which points of a recording were filled.

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "datafill/csv.hpp"
#include "datafill/viewer.hpp"
#include "options.hpp"

namespace {

constexpr const char* kUsage =
    "Usage: datafill_view --raw FILE --filled FILE --out FILE.html [options]\n"
    "The page contains the motion data. Open it in any web browser.\n"
    "  --raw FILE      the recording before filling\n"
    "  --filled FILE   the same recording after filling\n"
    "  --out FILE      the page to write; must not exist yet\n"
    "  --truth FILE    the true positions, if known, to show the errors\n"
    "  --start N       first frame to show (default 0)\n"
    "  --frames N      how many frames to show (default all)\n";

int run(int argc, char** argv) {
    using namespace datafill;
    std::string raw, filled, out, truthPath;
    ViewerOptions options;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--raw") raw = value;
        else if (option == "--filled") filled = value;
        else if (option == "--out") out = value;
        else if (option == "--truth") truthPath = value;
        else if (option == "--start") options.start = parseInteger<std::size_t>(option, value);
        else if (option == "--frames") options.frames = parseInteger<std::size_t>(option, value);
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (raw.empty() || filled.empty() || out.empty()) throw std::invalid_argument("--raw, --filled and --out are required");
    if (std::filesystem::exists(out)) throw std::runtime_error(out + " already exists");

    const Sequence before = readCsv(raw), after = readCsv(filled);
    options.title = std::filesystem::path(filled).filename().string();
    Sequence truth;
    if (!truthPath.empty()) {
        truth = readCsv(truthPath);
        options.truth = &truth;
    }
    const FillComparison comparison = compareFill(before, after);
    const std::string page = viewerPage(before, after, options);
    std::ofstream file(out, std::ios::binary);
    file.write(page.data(), static_cast<std::streamsize>(page.size()));
    file.close();
    if (!file) throw std::runtime_error("cannot write " + out);

    std::printf("%zu points filled, %zu still missing\n", comparison.filled, comparison.stillMissing);
    if (comparison.changed > 0) std::printf("WARNING: measured points changed or removed by the fill: %zu\n", comparison.changed);
    std::printf("Wrote %s (%.1f MB)\n", out.c_str(), static_cast<double>(page.size()) / 1e6);
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
