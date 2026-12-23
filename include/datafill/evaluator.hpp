#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "datafill/filler.hpp"
#include "datafill/masker.hpp"
#include "datafill/sequence.hpp"

namespace datafill {

/// A change of step this large between frames shows as a jump. A fill that is smooth but
/// wrong stays far below it, however fast the marker really moves.
inline constexpr double kJumpMm = 20;

/// Raw error samples for one row of a report. Only gaps are scored: velocity and
/// acceleration use the steps that touch at least one filled frame.
struct Errors {
    std::size_t hidden = 0;            ///< Hidden points with a known true position.
    std::size_t unfilled = 0;          ///< Of those, points the method left missing. They have no error samples.
    std::vector<double> position;      ///< mm
    std::vector<double> velocity;      ///< mm/s
    std::vector<double> acceleration;  ///< mm/s^2
    std::vector<double> edgeJump;      ///< mm: error in the step between a measured and a filled frame.
    std::vector<double> segment;       ///< mm: error in distance to each other marker on the same segment.

    /// Frames where the error's step changes by more than kJumpMm. Averages hide these.
    std::size_t jumps = 0;
    double worstJump = 0;              ///< mm: largest such change.

    void append(const Errors& other);
};

struct ReportRow {
    std::string label;
    Errors errors;
};

struct Report {
    std::string method;
    Errors overall;
    std::vector<ReportRow> byGapLength;
    std::vector<ReportRow> byMarkersMissing;  ///< Markers missing at once, in the frame scored.
    std::vector<ReportRow> byGapPlacement;    ///< Interior gaps, or gaps touching the start or end.
    std::size_t frames = 0;
    double fillSeconds = 0;

    explicit Report(std::string methodName);
};

/// Adds the errors of one filled sequence to `report`. `masked` defines the gaps.
void score(const Sequence& truth, const Sequence& masked, const Sequence& filled, Report& report);

/// Hides points in every sequence, fills them and scores the result. The gaps depend
/// only on the source, config and seed, so every method is scored on the same ones.
Report evaluate(const SequenceSource& source, const Filler& filler, const MaskConfig& config, std::uint64_t seed);

/// Both return NaN when there are no samples.
double mean(const std::vector<double>& samples);
double percentile(std::vector<double> samples, double fraction);

std::string formatReport(const Report& report);

/// One column per method. The reports must come from the same source, config and seed.
std::string formatComparison(const std::vector<Report>& reports);

}  // namespace datafill
