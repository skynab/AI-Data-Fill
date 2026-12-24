#include "datafill/engine.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "datafill/baselines.hpp"

namespace datafill {

FillResult fillGaps(const Sequence& recording, const FillOptions& options) {
    std::vector<bool> chosen(recording.markers(), options.markers.empty());
    for (const std::size_t m : options.markers) {
        if (m >= recording.markers()) throw std::invalid_argument("there is no marker " + std::to_string(m));
        chosen[m] = true;
    }
    for (std::size_t t = 0; t < recording.frames(); ++t) {
        for (std::size_t m = 0; m < recording.markers(); ++m) {
            if (recording.valid(t, m) && !isFinite(recording.point(t, m))) {
                throw std::invalid_argument("marker " + std::to_string(m) + " has no finite position in frame " + std::to_string(t) +
                                            ", but is marked as valid");
            }
        }
    }

    std::vector<FilledGap> gaps;
    for (std::size_t m = 0; m < recording.markers(); ++m) {
        if (!chosen[m]) continue;
        for (const Gap& gap : findGaps(recording, m)) {
            const std::size_t length = gap.end - gap.begin;
            if (length == recording.frames()) continue;  // Never measured.
            if (options.maxGap == 0 || length <= options.maxGap) gaps.push_back({m, gap.begin, gap.end});
        }
    }

    const auto tell = [&](double done) {
        if (options.progress && !options.progress(done)) throw Cancelled();
    };
    FillResult result;
    try {
        tell(0);
        if (gaps.empty()) {
            result.filled = recording;
        } else {
            BlendedConfig config;
            config.only = gaps;
            if (options.progress) config.progress = [&](double done) { return options.progress(done * 0.98); };
            result.filled = BlendedFiller(std::move(config)).fill(recording);
            std::vector<GapCheck> checks = checkFills(recording, result.filled, gaps);
            for (std::size_t i = 0; i < gaps.size(); ++i) result.gaps.push_back({gaps[i], std::move(checks[i])});
        }
        tell(1);
    } catch (const Cancelled&) {
        return {true, recording, {}};
    }
    return result;
}

}  // namespace datafill
