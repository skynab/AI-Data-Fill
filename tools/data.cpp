// Checks and summarises a dataset, and assigns each group of recordings to a split.

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/csv.hpp"
#include "datafill/dataset.hpp"
#include "datafill/evaluator.hpp"
#include "datafill/synthetic.hpp"
#include "options.hpp"

namespace {

constexpr const char* kUsage =
    "Usage: datafill_data --dir DIR [options]\n"
    "Checks every recording, prints a summary and gives new groups a split in DIR/splits.txt.\n"
    "  --dir DIR       the dataset folder\n"
    "  --synthetic N   first fill DIR, which must be new or empty, with N synthetic recordings\n"
    "  --seed N        seed for the synthetic recordings (default 1)\n";

int run(int argc, char** argv) {
    using namespace datafill;
    namespace fs = std::filesystem;
    std::string dir;
    SyntheticConfig synthetic;
    synthetic.sequences = 0;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--dir") dir = value;
        else if (option == "--synthetic") synthetic.sequences = parseInteger<std::size_t>(option, value);
        else if (option == "--seed") synthetic.seed = parseInteger<std::uint64_t>(option, value);
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (dir.empty()) throw std::invalid_argument("--dir is required");

    if (synthetic.sequences > 0) {
        if (fs::exists(dir) && !fs::is_empty(dir)) throw std::runtime_error(dir + " is not empty");
        fs::create_directories(dir);
        const SyntheticSource source(synthetic);
        for (std::size_t i = 0; i < source.size(); ++i) {
            char name[32];
            std::snprintf(name, sizeof name, "body%04zu.csv", i + 1);
            writeCsv(source.load(i), fs::path(dir) / name);
        }
    }

    const std::vector<RecordingFile> files = findRecordings(dir);
    if (files.empty()) throw std::runtime_error("no .csv recordings in " + dir);

    std::set<std::string> groups;
    std::set<std::vector<std::string>> markerSets;
    std::set<float> frameRates;
    std::size_t problems = 0, points = 0, missing = 0, alreadyFilled = 0, edgeGaps = 0, neverMeasured = 0;
    std::size_t shortest = std::numeric_limits<std::size_t>::max(), longest = 0, frames = 0;
    double seconds = 0;
    std::vector<double> gapLengths;
    std::array<float, 3> low, high;
    low.fill(std::numeric_limits<float>::infinity());
    high.fill(-std::numeric_limits<float>::infinity());
    for (const RecordingFile& file : files) {
        Sequence s;
        try {
            s = readCsv(file.path);
        } catch (const std::runtime_error& error) {
            std::fprintf(stderr, "error: %s\n", error.what());
            ++problems;
            continue;
        }
        alreadyFilled += countAlreadyFilled(s);
        hideAlreadyFilled(s);  // As training and scoring do.
        groups.insert(file.group);
        markerSets.insert(s.markerNames);
        frameRates.insert(s.frameRate());
        frames += s.frames();
        shortest = std::min(shortest, s.frames());
        longest = std::max(longest, s.frames());
        seconds += static_cast<double>(s.frames()) / s.frameRate();
        points += s.frames() * s.markers();
        for (std::size_t m = 0; m < s.markers(); ++m) {
            for (const Gap& gap : findGaps(s, m)) {
                missing += gap.end - gap.begin;
                const bool atStart = gap.begin == 0, atEnd = gap.end == s.frames();
                if (atStart && atEnd) {
                    ++neverMeasured;
                    continue;
                }
                gapLengths.push_back(static_cast<double>(gap.end - gap.begin));
                if (atStart || atEnd) ++edgeGaps;
            }
        }
        for (std::size_t i = 0; i < s.points().size(); ++i) {
            low[i % 3] = std::min(low[i % 3], s.points()[i]);  // Comparisons with NaN keep the old value.
            high[i % 3] = std::max(high[i % 3], s.points()[i]);
        }
    }
    if (problems > 0) throw std::runtime_error(std::to_string(problems) + " unusable recordings; splits were not changed");

    std::printf("recordings      %zu in %zu groups\n", files.size(), groups.size());
    std::printf("length          %zu frames, %.1f minutes (recordings: %zu to %zu frames)\n", frames, seconds / 60, shortest, longest);
    std::printf("markers         %zu\n", markerSets.begin()->size());
    std::printf("frame rate      %g\n", static_cast<double>(*frameRates.begin()));
    const char axes[] = {'x', 'y', 'z'};
    for (std::size_t a = 0; a < 3; ++a) {
        std::printf("range of %c      %.0f to %.0f mm\n", axes[a], static_cast<double>(low[a]), static_cast<double>(high[a]));
    }
    std::printf("missing points  %.2f%%\n", points > 0 ? 100.0 * static_cast<double>(missing) / static_cast<double>(points) : 0.0);
    if (alreadyFilled > 0) {
        std::printf("already filled  %.2f%% (included in the missing points and gaps, as they are not used)\n",
                    100.0 * static_cast<double>(alreadyFilled) / static_cast<double>(points));
    }
    if (!gapLengths.empty()) {
        std::printf("gaps            %zu (%zu touch a start or end)\n", gapLengths.size(), edgeGaps);
        std::printf("gap length      median %.0f, 95th percentile %.0f, longest %.0f frames\n", percentile(gapLengths, 0.5),
                    percentile(gapLengths, 0.95), *std::max_element(gapLengths.begin(), gapLengths.end()));
    }
    if (neverMeasured > 0) std::printf("never measured  %zu markers, counted once per recording\n", neverMeasured);
    if (markerSets.size() > 1) std::printf("WARNING: %zu different marker lists; one model needs the same markers in the same order\n", markerSets.size());
    if (frameRates.size() > 1) std::printf("WARNING: %zu different frame rates; one model needs a single rate\n", frameRates.size());

    const Splits before = readSplits(dir), after = assignSplits(groups, before);
    if (after != before) writeSplits(after, dir);
    std::printf("\nSplits (%zu new, in %s):\n", after.size() - before.size(), (fs::path(dir) / "splits.txt").string().c_str());
    for (const Split split : {Split::training, Split::validation, Split::test}) {
        const auto count = std::count_if(groups.begin(), groups.end(), [&](const auto& g) { return after.at(g) == split; });
        std::printf("  %-12s  %lld groups\n", toString(split), static_cast<long long>(count));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
