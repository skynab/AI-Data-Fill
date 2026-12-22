#pragma once

#include <cstddef>
#include <cstdint>

#include "datafill/sequence.hpp"

namespace datafill {

struct SyntheticConfig {
    std::size_t sequences = 20;
    std::size_t frames = 1000;
    float frameRate = 120;
    std::size_t markersPerSegment = 3;
    double noiseMm = 0.1;       ///< Standard deviation of sensor noise, per axis.
    double skinMotionMm = 3.0;  ///< Largest slow drift of a marker relative to its bone, per axis.
    std::uint64_t seed = 1;
};

/// Markers on a jointed 15-segment body with smooth random motion.
///
/// It exercises the code before real data arrives. It is not a model of human
/// movement, so scores on it do not predict accuracy on real captures.
class SyntheticSource : public SequenceSource {
public:
    explicit SyntheticSource(SyntheticConfig config);

    std::size_t size() const override { return config_.sequences; }

    /// The same config and index always give the same sequence. Body size and
    /// marker placement vary between sequences; marker order does not.
    Sequence load(std::size_t index) const override;

private:
    SyntheticConfig config_;
};

}  // namespace datafill
