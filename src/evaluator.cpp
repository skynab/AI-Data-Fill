#include "datafill/evaluator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "datafill/random.hpp"

namespace datafill {
namespace {

struct Bucket {
    const char* label;
    std::size_t last;  ///< Largest value in the bucket.
};

constexpr std::size_t kNoLimit = std::numeric_limits<std::size_t>::max();
constexpr Bucket kGapLengths[] = {{"1 frame", 1},       {"2-5 frames", 5},     {"6-15 frames", 15},
                                  {"16-30 frames", 30}, {"31-60 frames", 60},  {"61-120 frames", 120},
                                  {"121+ frames", kNoLimit}};
constexpr Bucket kMarkersMissing[] = {{"1 marker", 1},       {"2-4 markers", 4},   {"5-8 markers", 8},
                                      {"9-16 markers", 16}, {"17+ markers", kNoLimit}};

template <std::size_t N>
std::vector<ReportRow> makeRows(const Bucket (&buckets)[N]) {
    std::vector<ReportRow> rows;
    for (const Bucket& bucket : buckets) rows.push_back({bucket.label, {}});
    return rows;
}

template <std::size_t N>
std::size_t bucketOf(const Bucket (&buckets)[N], std::size_t value) {
    std::size_t i = 0;
    while (value > buckets[i].last) ++i;
    return i;
}

void append(std::vector<double>& to, const std::vector<double>& from) { to.insert(to.end(), from.begin(), from.end()); }

std::string formatRow(const std::string& label, const Errors& e) {
    char line[256];
    std::snprintf(line, sizeof line, "%-20s %9zu %8zu %9.2f %9.2f %9.2f %9.1f %10.0f %9.2f %9.2f %6zu %7.1f\n", label.c_str(),
                  e.hidden, e.unfilled, mean(e.position), percentile(e.position, 0.5), percentile(e.position, 0.95),
                  mean(e.velocity), mean(e.acceleration), mean(e.edgeJump), mean(e.segment), e.jumps, e.worstJump);
    return line;
}

}  // namespace

void Errors::append(const Errors& other) {
    hidden += other.hidden;
    unfilled += other.unfilled;
    jumps += other.jumps;
    worstJump = std::max(worstJump, other.worstJump);
    datafill::append(position, other.position);
    datafill::append(velocity, other.velocity);
    datafill::append(acceleration, other.acceleration);
    datafill::append(edgeJump, other.edgeJump);
    datafill::append(segment, other.segment);
}

Report::Report(std::string methodName)
    : method(std::move(methodName)),
      byGapLength(makeRows(kGapLengths)),
      byMarkersMissing(makeRows(kMarkersMissing)),
      byGapPlacement{{"interior", {}}, {"touches an end", {}}} {}

void score(const Sequence& truth, const Sequence& masked, const Sequence& filled, Report& report) {
    const std::size_t frames = truth.frames();
    const std::size_t markers = truth.markers();
    for (const Sequence* s : {&masked, &filled}) {
        if (s->frames() != frames || s->markers() != markers) {
            throw std::invalid_argument("sequences to score must have the same shape");
        }
    }

    std::vector<std::size_t> missingAt(frames, 0);
    for (std::size_t t = 0; t < frames; ++t) {
        for (std::size_t m = 0; m < markers; ++m) missingAt[t] += masked.valid(t, m) ? 0 : 1;
    }

    const double rate = truth.frameRate();
    for (std::size_t m = 0; m < markers; ++m) {
        const auto known = [&](std::size_t t) { return truth.valid(t, m) && filled.valid(t, m); };
        const auto error = [&](std::size_t t) { return filled.point(t, m) - truth.point(t, m); };

        for (const Gap gapFrames : findGaps(masked, m)) {
            const std::size_t begin = gapFrames.begin, end = gapFrames.end;

            // Each sample belongs to a frame inside the gap, which decides its row in byMarkersMissing.
            std::vector<Errors> perCount(report.byMarkersMissing.size());
            const auto at = [&](std::size_t t) -> Errors& {
                return perCount[bucketOf(kMarkersMissing, missingAt[std::clamp(t, begin, end - 1)])];
            };

            for (std::size_t t = begin; t < end; ++t) {
                if (!truth.valid(t, m)) continue;  // Missing in the recording itself: nothing to compare with.
                ++at(t).hidden;
                if (!filled.valid(t, m)) {
                    ++at(t).unfilled;
                    continue;
                }
                at(t).position.push_back(length(error(t)));
                if (truth.segments.empty() || truth.segments[m] < 0) continue;
                for (std::size_t k = 0; k < markers; ++k) {
                    if (k == m || truth.segments[k] != truth.segments[m]) continue;
                    if (!truth.valid(t, k) || !filled.valid(t, k)) continue;
                    const float trueDistance = length(truth.point(t, m) - truth.point(t, k));
                    const float filledDistance = length(filled.point(t, m) - filled.point(t, k));
                    at(t).segment.push_back(std::abs(filledDistance - trueDistance));
                }
            }
            // Steps from t - 1 to t, including the ones into and out of the gap.
            for (std::size_t t = std::max<std::size_t>(begin, 1); t <= end && t < frames; ++t) {
                if (!known(t - 1) || !known(t)) continue;
                const double jump = length(error(t) - error(t - 1));
                at(t).velocity.push_back(jump * rate);
                if (t == begin || t == end) at(t).edgeJump.push_back(jump);
            }
            // Second differences centred on t that touch the gap.
            for (std::size_t t = std::max<std::size_t>(begin, 2) - 1; t <= end && t + 1 < frames; ++t) {
                if (!known(t - 1) || !known(t) || !known(t + 1)) continue;
                const Vec3 second = error(t + 1) - error(t) * 2 + error(t - 1);
                const double change = length(second);
                at(t).acceleration.push_back(change * rate * rate);
                at(t).jumps += change > kJumpMm;
                at(t).worstJump = std::max(at(t).worstJump, change);
            }

            Errors gap;
            for (std::size_t i = 0; i < perCount.size(); ++i) {
                report.byMarkersMissing[i].errors.append(perCount[i]);
                gap.append(perCount[i]);
            }
            report.byGapLength[bucketOf(kGapLengths, end - begin)].errors.append(gap);
            report.byGapPlacement[begin == 0 || end == frames ? 1 : 0].errors.append(gap);
            report.overall.append(gap);
        }
    }
}

Report evaluate(const SequenceSource& source, const Filler& filler, const MaskConfig& config, std::uint64_t seed) {
    Report report(filler.name());
    for (std::size_t i = 0; i < source.size(); ++i) {
        const Sequence truth = source.load(i);
        const Sequence masked = hidePoints(truth, config, deriveSeed(seed, i));

        const auto start = std::chrono::steady_clock::now();
        const Sequence filled = filler.fill(masked);
        report.fillSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        report.frames += truth.frames();
        score(truth, masked, filled, report);
    }
    return report;
}

double mean(const std::vector<double>& samples) {
    if (samples.empty()) return std::numeric_limits<double>::quiet_NaN();
    return std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
}

double percentile(std::vector<double> samples, double fraction) {
    if (samples.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(samples.begin(), samples.end());
    const double position = fraction * static_cast<double>(samples.size() - 1);
    const auto below = static_cast<std::size_t>(position);
    const std::size_t above = std::min(below + 1, samples.size() - 1);
    return std::lerp(samples[below], samples[above], position - static_cast<double>(below));
}

std::string formatReport(const Report& report) {
    char line[256];
    std::snprintf(line, sizeof line, "Method: %s\nFill time: %.2f us per frame over %zu frames\n\n",
                  report.method.c_str(), report.fillSeconds * 1e6 / static_cast<double>(report.frames), report.frames);
    std::string text = line;
    std::snprintf(line, sizeof line, "%-20s %9s %8s %9s %9s %9s %9s %10s %9s %9s %6s %7s\n", "", "hidden", "unfilled",
                  "pos mean", "pos med", "pos p95", "velocity", "accel", "edge", "segment", "jumps", "worst");
    text += line;
    std::snprintf(line, sizeof line, "%-20s %9s %8s %9s %9s %9s %9s %10s %9s %9s %6s %7s\n", "", "points", "points", "mm", "mm",
                  "mm", "mm/s", "mm/s^2", "mm", "mm", ">20mm", "mm");
    text += line;
    text += formatRow("all gaps", report.overall);

    const std::pair<const char*, const std::vector<ReportRow>*> sections[] = {
        {"By gap length", &report.byGapLength},
        {"By markers missing at once", &report.byMarkersMissing},
        {"By gap placement", &report.byGapPlacement}};
    for (const auto& [title, rows] : sections) {
        text += std::string("\n") + title + "\n";
        for (const ReportRow& row : *rows) {
            if (row.errors.hidden > 0) text += formatRow("  " + row.label, row.errors);
        }
    }
    return text;
}

std::string formatComparison(const std::vector<Report>& reports) {
    if (reports.empty()) return "";
    char cell[64];
    std::string text;
    const auto addRow = [&](const std::string& label, const auto& value, int decimals) {
        std::snprintf(cell, sizeof cell, "  %-24s", label.c_str());
        text += cell;
        for (const Report& report : reports) {
            std::snprintf(cell, sizeof cell, " %10.*f", decimals, static_cast<double>(value(report)));
            text += cell;
        }
        text += "\n";
    };
    const auto addTitle = [&](const char* title) {
        std::snprintf(cell, sizeof cell, "%-26s", title);
        text += cell;
        for (const Report& report : reports) {
            std::snprintf(cell, sizeof cell, " %10s", report.method.c_str());
            text += cell;
        }
        text += "\n";
    };

    addTitle("All gaps");
    addRow("position mean, mm", [](const Report& r) { return mean(r.overall.position); }, 2);
    addRow("position median, mm", [](const Report& r) { return percentile(r.overall.position, 0.5); }, 2);
    addRow("position p95, mm", [](const Report& r) { return percentile(r.overall.position, 0.95); }, 2);
    addRow("velocity mean, mm/s", [](const Report& r) { return mean(r.overall.velocity); }, 1);
    addRow("accel mean, mm/s^2", [](const Report& r) { return mean(r.overall.acceleration); }, 0);
    addRow("edge jump mean, mm", [](const Report& r) { return mean(r.overall.edgeJump); }, 2);
    addRow("jumps over 20 mm", [](const Report& r) { return r.overall.jumps; }, 0);
    addRow("worst jump, mm", [](const Report& r) { return r.overall.worstJump; }, 1);
    addRow("segment mean, mm", [](const Report& r) { return mean(r.overall.segment); }, 2);
    addRow("unfilled points", [](const Report& r) { return r.overall.unfilled; }, 0);
    addRow("fill time, us per frame",
           [](const Report& r) { return r.fillSeconds * 1e6 / static_cast<double>(r.frames); }, 1);

    const std::pair<const char*, std::vector<ReportRow> Report::*> sections[] = {
        {"Position mean, mm", &Report::byGapLength},
        {"Position mean, mm", &Report::byMarkersMissing},
        {"Position mean, mm", &Report::byGapPlacement}};
    for (const auto& [title, rows] : sections) {
        text += "\n";
        addTitle(title);
        const std::vector<ReportRow>& labels = reports.front().*rows;
        for (std::size_t i = 0; i < labels.size(); ++i) {
            if (labels[i].errors.hidden == 0) continue;
            addRow(labels[i].label, [&, member = rows](const Report& r) { return mean((r.*member)[i].errors.position); }, 2);
        }
    }
    return text;
}

}  // namespace datafill
