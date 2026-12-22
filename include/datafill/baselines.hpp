#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "datafill/filler.hpp"

namespace datafill {

// None of these can extrapolate a marker's own track, so linear and cubic repeat the
// nearest measured position in gaps that touch the start or end of the sequence.
// Every baseline fills every gap of any marker that was measured at least once.

/// Straight line between the measured points on either side of each gap.
class LinearFiller : public Filler {
public:
    std::string name() const override { return "linear"; }

protected:
    void predict(const Sequence& input, Sequence& output) const override;
};

/// Natural cubic spline through all of the marker's measured points.
class CubicFiller : public Filler {
public:
    std::string name() const override { return "cubic"; }

protected:
    void predict(const Sequence& input, Sequence& output) const override;
};

struct RigidConfig {
    /// A helper's distance to the missing marker may vary by at most this much (standard deviation).
    double maxVariationMm = 20;
    std::size_t maxHelpers = 6;
};

/// Carries the marker along with the visible markers that move most rigidly with it.
///
/// Helpers are found from the recording itself, so segment labels are not needed. The
/// fit starts from the measured frame on each side of the gap and the two results are
/// blended, so the fill meets the measured points. Frames without helpers are linear.
class RigidFiller : public Filler {
public:
    explicit RigidFiller(RigidConfig config = {}) : config_(config) {}
    std::string name() const override { return "rigid"; }

protected:
    void predict(const Sequence& input, Sequence& output) const override;

private:
    RigidConfig config_;
};

struct CombinedConfig {
    /// A helper is trusted if its distance to the missing marker varies by at most this
    /// much (standard deviation).
    double trustedVariationMm = 5;
    /// Trusted helpers that must stay visible for the whole gap to choose the rigid fill.
    std::size_t minTrustedHelpers = 2;
};

/// Picks the rigid or the cubic fill for each gap.
///
/// Gaps with enough trusted helpers are rigid. So are gaps touching the start or end,
/// where cubic can only repeat the nearest measured position. The rest are cubic. The
/// choice is made once per gap, so the fill never switches method part-way through.
class CombinedFiller : public Filler {
public:
    explicit CombinedFiller(CombinedConfig config = {}) : config_(config) {}
    std::string name() const override { return "combined"; }

protected:
    void predict(const Sequence& input, Sequence& output) const override;

private:
    CombinedConfig config_;
};

struct PcaConfig {
    /// Keep the fewest components that explain this share of the variance.
    double explainedVariance = 0.95;
    /// Stopping early is deliberate: with many markers missing at once, long runs drift
    /// away from the interpolated starting point and get worse.
    std::size_t maxIterations = 20;
    /// Stop once the filled values change by less than this (root mean square).
    double toleranceMm = 0.01;
};

/// Low-rank reconstruction fitted to the recording being filled.
///
/// Body position and orientation are removed from each frame. Starting from linear
/// interpolation, it alternates between fitting principal components to the measured
/// values and replacing the missing ones with their reconstruction, offset so that each
/// fill meets the measured points.
class PcaFiller : public Filler {
public:
    explicit PcaFiller(PcaConfig config = {}) : config_(config) {}
    std::string name() const override { return "pca"; }

protected:
    void predict(const Sequence& input, Sequence& output) const override;

private:
    PcaConfig config_;
};

/// The hold method followed by the baselines, with default settings.
std::vector<std::unique_ptr<Filler>> allBaselines();

}  // namespace datafill
