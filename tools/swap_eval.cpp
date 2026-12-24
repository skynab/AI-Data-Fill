// Scores swap detection by swapping markers in good recordings.

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "datafill/dataset.hpp"
#include "datafill/random.hpp"
#include "datafill/swaps.hpp"
#include "options.hpp"

namespace {

using namespace datafill;

constexpr const char* kUsage =
    "Usage: datafill_swap_eval --data DIR [options]\n"
    "Counts what is reported in the recordings as they are, then swaps two nearby markers in\n"
    "each and counts how often that is found.\n"
    "  --data DIR      dataset of recordings with the right names\n"
    "  --split NAME    training, validation or test (default validation)\n"
    "  --near F        how close the two markers are when swapped, at most, mm (default 250)\n"
    "  --confidence F  report swaps at least this sure (default 20)\n"
    "  --seed N        seed for the swaps (default 1)\n";

struct Tally {
    std::size_t tried = 0, found = 0, exact = 0, others = 0;
};

int run(int argc, char** argv) {
    std::string data;
    Split split = Split::validation;
    double near = 250;
    SwapConfig config;
    std::uint64_t seed = 1;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--data") data = value;
        else if (option == "--split") split = parseSplit(value);
        else if (option == "--near") near = parseReal(option, value);
        else if (option == "--confidence") config.minConfidence = parseReal(option, value);
        else if (option == "--seed") seed = parseInteger<std::uint64_t>(option, value);
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (data.empty()) throw std::invalid_argument("--data is required");
    std::vector<Sequence> recordings = loadSplit(data, split);

    // Whatever is reported in the recordings as they are is undone, so it is not counted again below.
    std::vector<std::vector<MarkerSwap>> already(recordings.size());
    const auto forEach = [&](const auto& work) {
        std::vector<std::thread> threads;
        const std::size_t count = std::max(1u, std::min(6u, std::thread::hardware_concurrency()));
        for (std::size_t k = 0; k < count; ++k) {
            threads.emplace_back([&, k] {
                for (std::size_t i = k; i < recordings.size(); i += count) work(i);
            });
        }
        for (std::thread& thread : threads) thread.join();
    };
    forEach([&](std::size_t i) { already[i] = findSwaps(recordings[i], config); });
    std::size_t reports = 0, affected = 0;
    double minutes = 0;
    for (std::size_t i = 0; i < recordings.size(); ++i) {
        const Sequence& s = recordings[i];
        minutes += static_cast<double>(s.frames()) / s.frameRate() / 60;
        reports += already[i].size();
        affected += !already[i].empty();
        for (const MarkerSwap& swap : already[i]) {
            std::printf("  recording %zu: %s and %s, frames %zu to %zu of %zu, confidence %.0f\n", i, s.markerNames[swap.a].c_str(),
                        s.markerNames[swap.b].c_str(), swap.begin, swap.end - 1, s.frames(), swap.confidence);
        }
        undoSwaps(recordings[i], already[i]);
    }
    std::printf("As they are: %zu swaps reported in %zu of %zu recordings (%.0f minutes)\n\n", reports, affected, recordings.size(), minutes);

    std::printf("%-34s %6s %8s %14s %14s\n", "One swap put into each recording", "tried", "found", "to the frame", "wrong reports");
    for (const bool hidden : {false, true}) {
        for (const std::size_t span : {3, 15, 60, 200}) {
            std::vector<Tally> tallies(recordings.size());
            forEach([&](std::size_t i) {
                const Sequence& truth = recordings[i];
                constexpr std::size_t kHidden = 15;  // Frames both are missing before the swap, and after it.
                if (truth.frames() < 2 * span + 2 * kHidden + 20) return;
                Random random(deriveSeed(deriveSeed(seed, span + hidden), i));
                const std::size_t begin = random.integer(kHidden + 5, truth.frames() - span - kHidden - 5), end = begin + span;
                std::vector<std::pair<std::size_t, std::size_t>> pairs;
                for (std::size_t a = 0; a < truth.markers(); ++a) {
                    for (std::size_t b = a + 1; b < truth.markers(); ++b) {
                        if (truth.valid(begin, a) && truth.valid(begin, b) && length(truth.point(begin, a) - truth.point(begin, b)) <= near) {
                            pairs.push_back({a, b});
                        }
                    }
                }
                if (pairs.empty()) return;
                const auto [a, b] = pairs[random.integer(0, pairs.size() - 1)];
                Sequence swapped = truth;
                undoSwaps(swapped, {{a, b, begin, end, 0}});  // Doing and undoing are the same.
                for (std::size_t k = 1; hidden && k <= kHidden; ++k) {
                    for (const std::size_t m : {a, b}) {
                        swapped.setMissing(begin - k, m);
                        swapped.setMissing(end + k - 1, m);
                    }
                }
                Tally& tally = tallies[i];
                ++tally.tried;
                for (const MarkerSwap& s : findSwaps(swapped, config)) {
                    const std::size_t both = std::min(s.end, end) - std::min(std::min(s.end, end), std::max(s.begin, begin));
                    const std::size_t either = std::max(s.end, end) - std::min(s.begin, begin);
                    if (s.a == a && s.b == b && static_cast<double>(both) >= 0.6 * static_cast<double>(either)) {
                        ++tally.found;
                        tally.exact += s.begin == begin && s.end == end;
                    } else {
                        ++tally.others;
                    }
                }
            });
            Tally sum;
            for (const Tally& t : tallies) {
                sum.tried += t.tried;
                sum.found += t.found;
                sum.exact += t.exact;
                sum.others += t.others;
            }
            const auto percent = [&](std::size_t n) { return 100.0 * static_cast<double>(n) / static_cast<double>(std::max<std::size_t>(1, sum.tried)); };
            std::printf("%-22s %4zu frames %6zu %7.1f%% %13.1f%% %14zu\n", hidden ? "unseen at both ends," : "in plain sight,", span, sum.tried,
                        percent(sum.found), percent(sum.exact), sum.others);
            std::fflush(stdout);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
