#include "datafill/masker.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "datafill/random.hpp"

namespace datafill {
namespace {

void check(const MaskConfig& c) {
    if (c.maxGap == 0) throw std::invalid_argument("maxGap must be at least 1");
    if (c.maxGroup < 2) throw std::invalid_argument("maxGroup must be at least 2");
    if (!(c.targetFraction >= 0 && c.targetFraction < 1)) {
        throw std::invalid_argument("targetFraction must be in [0, 1)");
    }
    const double weights[] = {c.singleWeight, c.groupWeight, c.wholeFrameWeight, c.edgeWeight};
    for (double w : weights) {
        if (!(w >= 0)) throw std::invalid_argument("gap weights must not be negative");
    }
    if (!(std::accumulate(std::begin(weights), std::end(weights), 0.0) > 0)) {
        throw std::invalid_argument("at least one gap weight must be positive");
    }
}

/// Between 1 and `longest`, with equal probability per doubling of length.
std::size_t gapLength(Random& random, std::size_t longest) {
    const double drawn = std::exp(random.uniform(0, std::log(static_cast<double>(longest) + 1)));
    return std::clamp<std::size_t>(static_cast<std::size_t>(drawn), 1, longest);
}

/// `count` markers nearest to a random marker at `frame`, including itself. Markers
/// missing at that frame have no known position, so they come last.
std::vector<std::size_t> neighbours(const Sequence& clean, std::size_t frame, std::size_t count, Random& random) {
    const std::size_t centre = random.integer(0, clean.markers() - 1);
    std::vector<std::pair<float, std::size_t>> ranked;
    for (std::size_t m = 0; m < clean.markers(); ++m) {
        float distance = HUGE_VALF;
        if (m == centre) {
            distance = -1;
        } else if (clean.valid(frame, m) && clean.valid(frame, centre)) {
            distance = length(clean.point(frame, m) - clean.point(frame, centre));
        }
        ranked.emplace_back(distance, m);
    }
    std::sort(ranked.begin(), ranked.end());
    std::vector<std::size_t> chosen;
    for (std::size_t i = 0; i < std::min(count, ranked.size()); ++i) chosen.push_back(ranked[i].second);
    return chosen;
}

/// Length of the gap that hiding frames [begin, end) would produce, counting any
/// missing frames it touches.
std::size_t mergedLength(const Sequence& s, std::size_t marker, std::size_t begin, std::size_t end) {
    while (begin > 0 && !s.valid(begin - 1, marker)) --begin;
    while (end < s.frames() && !s.valid(end, marker)) ++end;
    return end - begin;
}

/// Lays randomly chosen stretches of real recordings over `masked`.
void copyGaps(Sequence& masked, const std::vector<GapPattern>& patterns, std::size_t longest, double target, Random& random) {
    std::vector<double> ends;  // Running total of frames, so every real frame is equally likely.
    double total = 0;
    for (const GapPattern& p : patterns) {
        if (p.markers != masked.markers() || p.missing.size() != p.frames * p.markers) {
            throw std::invalid_argument("gap patterns must have the same markers as the recording");
        }
        ends.push_back(total += static_cast<double>(p.frames));
    }
    if (!(total > 0)) throw std::invalid_argument("there are no gap patterns");

    std::size_t hidden = 0, fruitless = 0;
    while (static_cast<double>(hidden) < target && fruitless < 1000) {
        const double drawn = random.uniform(0, total);
        std::size_t chosen = 0;
        while (chosen + 1 < ends.size() && drawn >= ends[chosen]) ++chosen;
        const GapPattern& p = patterns[chosen];
        // The shorter of the two slides along the longer.
        const std::size_t frames = std::min(p.frames, masked.frames());
        const std::size_t from = random.integer(0, p.frames - frames), to = random.integer(0, masked.frames() - frames);
        std::size_t newlyHidden = 0;
        for (std::size_t m = 0; m < p.markers; ++m) {
            const auto missing = [&](std::size_t t) { return p.missing[(from + t) * p.markers + m] != 0; };
            for (std::size_t begin = 0; begin < frames; ++begin) {
                if (!missing(begin)) continue;
                std::size_t end = begin;
                while (end < frames && missing(end)) ++end;
                // Judge a gap by its real length, so that a piece of a long one is not passed off as short.
                std::size_t realBegin = from + begin, realEnd = from + end;
                while (realBegin > 0 && p.missing[(realBegin - 1) * p.markers + m]) --realBegin;
                while (realEnd < p.frames && p.missing[realEnd * p.markers + m]) ++realEnd;
                if (realEnd - realBegin <= longest && mergedLength(masked, m, to + begin, to + end) <= longest) {
                    for (std::size_t t = to + begin; t < to + end; ++t) {
                        if (!masked.valid(t, m)) continue;
                        masked.setMissing(t, m);
                        ++newlyHidden;
                    }
                }
                begin = end;
            }
        }
        hidden += newlyHidden;
        fruitless = newlyHidden > 0 ? 0 : fruitless + 1;
    }
}

}  // namespace

GapPattern gapPatternOf(const Sequence& recording) {
    GapPattern pattern{recording.frames(), recording.markers(), std::vector<std::uint8_t>(recording.validity().size())};
    for (std::size_t m = 0; m < recording.markers(); ++m) {
        for (const Gap& gap : findGaps(recording, m)) {
            if (gap.end - gap.begin == recording.frames()) continue;
            for (std::size_t t = gap.begin; t < gap.end; ++t) pattern.missing[t * recording.markers() + m] = 1;
        }
    }
    return pattern;
}

Sequence hidePoints(const Sequence& clean, const MaskConfig& config, std::uint64_t seed) {
    check(config);
    Sequence masked = clean;
    // At least one frame must remain, so a marker is never erased completely.
    if (clean.frames() < 2 || clean.markers() == 0) return masked;
    const std::size_t longest = std::min(config.maxGap, clean.frames() - 1);

    const auto measured = std::accumulate(clean.validity().begin(), clean.validity().end(), std::size_t{0});
    const double target = config.targetFraction * static_cast<double>(measured);
    const double singleEnd = config.singleWeight;
    const double groupEnd = singleEnd + config.groupWeight;
    const double wholeEnd = groupEnd + config.wholeFrameWeight;
    const double totalWeight = wholeEnd + config.edgeWeight;

    Random random(seed);
    if (config.patterns) {
        copyGaps(masked, *config.patterns, longest, target, random);
        return masked;
    }
    std::size_t hidden = 0;
    std::size_t rejectedInARow = 0;
    while (static_cast<double>(hidden) < target && rejectedInARow < 1000) {
        const double kind = random.uniform(0, totalWeight);
        const bool whole = kind >= groupEnd && kind < wholeEnd;
        const bool edge = kind >= wholeEnd;
        const bool group = edge ? random.unit() < 0.5 : kind >= singleEnd && kind < groupEnd;

        const std::size_t gap = gapLength(random, longest);
        const std::size_t lastStart = clean.frames() - gap;
        std::size_t begin = random.integer(0, lastStart);
        if (edge) begin = random.unit() < 0.5 ? 0 : lastStart;
        const std::size_t end = begin + gap;

        std::size_t count = 1;
        if (whole) count = clean.markers();
        if (group) count = random.integer(2, config.maxGroup);
        const std::vector<std::size_t> markers = neighbours(clean, begin, count, random);

        const bool fits = std::all_of(markers.begin(), markers.end(), [&](std::size_t m) {
            return mergedLength(masked, m, begin, end) <= longest;
        });
        std::size_t newlyHidden = 0;
        if (fits) {
            for (std::size_t m : markers) {
                for (std::size_t t = begin; t < end; ++t) {
                    if (!masked.valid(t, m)) continue;
                    masked.setMissing(t, m);
                    ++newlyHidden;
                }
            }
        }
        hidden += newlyHidden;
        rejectedInARow = newlyHidden > 0 ? 0 : rejectedInARow + 1;
    }
    return masked;
}

}  // namespace datafill
