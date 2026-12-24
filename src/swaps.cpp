#include "datafill/swaps.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace datafill {
namespace {

constexpr std::size_t kNever = static_cast<std::size_t>(-1);
constexpr double kWorstLink = 12;      ///< Most that one break in a marker's path can count.
constexpr double kWorstDistance = 9;   ///< Most that one unusual distance can count.
constexpr double kDistanceWeight = 0.25;  ///< Frames next to each other say much the same.
constexpr double kChange = 10;         ///< Cost of a swap starting or ending.

double quantile(std::vector<double>& samples, double part) {
    const auto place = samples.begin() + static_cast<std::ptrdiff_t>(part * static_cast<double>(samples.size() - 1));
    std::nth_element(samples.begin(), place, samples.end());
    return *place;
}

struct Helper {
    std::size_t marker;
    double distance, spread;  ///< Usual distance, and how much it varies, mm.
};

/// What is usual for one marker. Medians, so that swaps do not spoil it.
struct Habit {
    double bend = 0;  ///< Largest usual change of step between frames, mm.
    double step = 0;  ///< Largest usual step, mm.
    std::vector<Helper> helpers;
};

class Finder {
public:
    explicit Finder(const Sequence& s) : s_(s), last_(s.frames() * s.markers(), kNever), habits_(s.markers()) {
        for (std::size_t m = 0; m < s.markers(); ++m) learn(m);
    }

    /// Pairs that might be swapped somewhere: where a path breaks or resumes, the two would
    /// carry on better exchanged.
    std::vector<std::pair<std::size_t, std::size_t>> candidates() const {
        std::set<std::pair<std::size_t, std::size_t>> found;
        for (std::size_t a = 0; a < s_.markers(); ++a) {
            for (std::size_t t = 1; t < s_.frames(); ++t) {
                if (!s_.valid(t, a) || last(t, a) == kNever) continue;
                const double stay = link(t, a, a);
                if (last(t, a) + 1 == t && stay < 4) continue;
                for (std::size_t b = 0; b < s_.markers(); ++b) {
                    if (b == a || last(t, b) == kNever || found.count(std::minmax(a, b))) continue;
                    double before = stay, after = link(t, a, b);
                    if (s_.valid(t, b)) {
                        before += link(t, b, b);
                        after += link(t, b, a);
                    }
                    if (after < before) found.insert(std::minmax(a, b));
                }
            }
        }
        return {found.begin(), found.end()};
    }

    /// The most likely stretches in which a and b are swapped.
    void search(std::size_t a, std::size_t b, double minConfidence, std::vector<MarkerSwap>& found) const {
        const std::size_t frames = s_.frames();
        std::vector<std::array<double, 2>> own(frames);     // Cost of each frame, unswapped and swapped.
        std::vector<std::array<double, 2>> moves(frames);   // Cost of getting there, staying and changing.
        for (std::size_t t = 0; t < frames; ++t) {
            own[t] = {kDistanceWeight * (misfit(t, a, a, b) + misfit(t, b, b, a)), kDistanceWeight * (misfit(t, a, b, a) + misfit(t, b, a, b))};
            moves[t] = {0, kChange};
            if (t == 0) continue;
            for (const auto& [m, other] : {std::pair{a, b}, std::pair{b, a}}) {
                if (!s_.valid(t, m)) continue;
                moves[t][0] += link(t, m, m);
                moves[t][1] += link(t, m, other);
            }
        }
        std::array<double, 2> cost = own.empty() ? std::array<double, 2>{} : own[0];
        std::vector<std::array<bool, 2>> changed(frames);
        for (std::size_t t = 1; t < frames; ++t) {
            std::array<double, 2> next{};
            for (std::size_t state = 0; state < 2; ++state) {
                const double stay = cost[state] + moves[t][0], change = cost[1 - state] + moves[t][1];
                changed[t][state] = change < stay;
                next[state] = own[t][state] + std::min(stay, change);
            }
            cost = next;
        }
        std::vector<bool> swapped(frames);
        std::size_t state = cost[1] < cost[0];
        for (std::size_t t = frames; t-- > 0;) {
            swapped[t] = state == 1;
            if (changed[t][state]) state = 1 - state;
        }
        for (std::size_t t = 0; t < frames; ++t) {
            if (!swapped[t]) continue;
            MarkerSwap swap{a, b, t, t, 0};
            if (t > 0) swap.confidence += moves[t][0] - moves[t][1];
            for (; t < frames && swapped[t]; ++t) swap.confidence += own[t][0] - own[t][1];
            if (t < frames) swap.confidence += moves[t][0] - moves[t][1];
            swap.end = t;
            // The swap may start or end anywhere in a gap. Keep to frames where one of them was seen.
            while (swap.begin < swap.end && !seen(swap.begin, a, b)) ++swap.begin;
            while (swap.end > swap.begin && !seen(swap.end - 1, a, b)) --swap.end;
            if (swap.confidence >= minConfidence && swap.begin < swap.end) found.push_back(swap);
        }
    }

private:
    const Sequence& s_;
    std::vector<std::size_t> last_;  ///< frames * markers: the last frame before this one in which it was seen.
    std::vector<Habit> habits_;

    std::size_t last(std::size_t t, std::size_t m) const { return last_[t * s_.markers() + m]; }
    bool seen(std::size_t t, std::size_t a, std::size_t b) const { return s_.valid(t, a) || s_.valid(t, b); }

    void learn(std::size_t m) {
        std::vector<double> bends, steps;
        std::size_t last = kNever;
        for (std::size_t t = 0; t < s_.frames(); ++t) {
            last_[t * s_.markers() + m] = last;
            if (!s_.valid(t, m)) continue;
            if (t >= 1 && s_.valid(t - 1, m)) {
                const Vec3 step = s_.point(t, m) - s_.point(t - 1, m);
                steps.push_back(length(step));
                if (t >= 2 && s_.valid(t - 2, m)) bends.push_back(length(step - (s_.point(t - 1, m) - s_.point(t - 2, m))));
            }
            last = t;
        }
        Habit& habit = habits_[m];
        habit.bend = bends.empty() ? 10 : quantile(bends, 0.98) + 1;
        habit.step = steps.empty() ? 50 : 1.5 * quantile(steps, 0.98) + 2;

        constexpr std::size_t kFewest = 10, kMost = 8;
        const std::size_t stride = std::max<std::size_t>(1, s_.frames() / 300);
        std::vector<double> distances;
        for (std::size_t k = 0; k < s_.markers(); ++k) {
            if (k == m) continue;
            distances.clear();
            for (std::size_t t = 0; t < s_.frames(); t += stride) {
                if (s_.valid(t, m) && s_.valid(t, k)) distances.push_back(length(s_.point(t, m) - s_.point(t, k)));
            }
            if (distances.size() < kFewest) continue;
            const double usual = quantile(distances, 0.5);
            for (double& d : distances) d = std::abs(d - usual);
            habit.helpers.push_back({k, usual, 1.5 * quantile(distances, 0.5) + 3});
        }
        std::sort(habit.helpers.begin(), habit.helpers.end(), [](const Helper& x, const Helper& y) { return x.spread < y.spread; });
        // One to spare, because the other marker of a pair cannot help.
        if (habit.helpers.size() > kMost + 1) habit.helpers.resize(kMost + 1);
    }

    /// How badly the point called `m` carries on from where `from` was last seen.
    double link(std::size_t t, std::size_t m, std::size_t from) const {
        const std::size_t u = last(t, from);
        if (u == kNever) return 0;
        const Vec3 start = s_.point(u, from);
        Vec3 step;
        if (u > 0 && s_.valid(u - 1, from)) {
            step = start - s_.point(u - 1, from);
            if (length(step) > habits_[from].step) step = {};  // A break of its own.
        }
        const auto wait = static_cast<double>(t - u);
        constexpr double kFarthest = 150;  // A marker unseen for a while could be anywhere near.
        const double allowed = std::min(kFarthest, habits_[from].bend * wait * (wait + 1) / 2);
        const double off = length(s_.point(t, m) - start - step * static_cast<float>(allowed < kFarthest ? wait : 0)) / allowed;
        return std::min(kWorstLink, off * off);
    }

    /// How unusual the distances from the point called `m` are, if it is really `as`.
    double misfit(std::size_t t, std::size_t m, std::size_t as, std::size_t other) const {
        if (!s_.valid(t, m)) return 0;
        double sum = 0, count = 0;
        const Vec3 p = s_.point(t, m);
        for (const Helper& h : habits_[as].helpers) {
            if (h.marker == other || h.marker == m || !s_.valid(t, h.marker)) continue;
            const double off = (length(p - s_.point(t, h.marker)) - h.distance) / h.spread;
            sum += std::min(kWorstDistance, off * off);
            ++count;
        }
        return count > 0 ? sum / count : 0;
    }
};

}  // namespace

void undoSwaps(Sequence& recording, const std::vector<MarkerSwap>& swaps) {
    for (const MarkerSwap& swap : swaps) {
        if (swap.a >= recording.markers() || swap.b >= recording.markers() || swap.a == swap.b || swap.begin >= swap.end ||
            swap.end > recording.frames()) {
            throw std::invalid_argument("the swap does not fit the recording");
        }
        for (std::size_t t = swap.begin; t < swap.end; ++t) {
            const bool hadA = recording.valid(t, swap.a), hadB = recording.valid(t, swap.b);
            const Vec3 a = recording.point(t, swap.a), b = recording.point(t, swap.b);
            if (hadB) recording.setPoint(t, swap.a, b);
            else recording.setMissing(t, swap.a);
            if (hadA) recording.setPoint(t, swap.b, a);
            else recording.setMissing(t, swap.b);
        }
    }
}

std::vector<MarkerSwap> findSwaps(const Sequence& recording, const SwapConfig& config) {
    std::vector<MarkerSwap> all;
    Sequence fixed = recording;
    constexpr int kRounds = 6;  // Undoing one swap can bring another to light.
    for (int round = 0; round < kRounds; ++round) {
        const auto tell = [&](double done) {
            if (config.progress && !config.progress((round + done) / kRounds)) throw Cancelled();
        };
        tell(0);
        const Finder finder(fixed);
        const auto pairs = finder.candidates();
        std::vector<MarkerSwap> found;
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            tell(static_cast<double>(i) / static_cast<double>(pairs.size()));
            finder.search(pairs[i].first, pairs[i].second, config.minConfidence, found);
        }
        if (found.empty()) break;
        // Several pairs can explain the same trouble. Believe the best, and look again.
        std::sort(found.begin(), found.end(), [](const MarkerSwap& x, const MarkerSwap& y) { return x.confidence > y.confidence; });
        std::vector<MarkerSwap> chosen;
        for (const MarkerSwap& swap : found) {
            const bool clear = std::none_of(chosen.begin(), chosen.end(), [&](const MarkerSwap& other) {
                const bool shares = swap.a == other.a || swap.a == other.b || swap.b == other.a || swap.b == other.b;
                return shares && swap.begin < other.end && other.begin < swap.end;
            });
            if (clear) chosen.push_back(swap);
        }
        undoSwaps(fixed, chosen);
        all.insert(all.end(), chosen.begin(), chosen.end());
    }
    return all;
}

}  // namespace datafill
