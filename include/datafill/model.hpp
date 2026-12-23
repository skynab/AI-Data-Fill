#pragma once

// Needs LibTorch. Built only when DATAFILL_BUILD_MODEL is on.

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "datafill/filler.hpp"
#include "datafill/masker.hpp"
#include "datafill/sequence.hpp"

namespace datafill {

/// The fill the model starts from and corrects. Saved in model files: do not renumber.
enum class Base : std::int64_t { linear = 0, combined = 1, blended = 2 };

/// What the model sees for one sequence, built from measured points only.
struct ModelInput {
    torch::Tensor features;  ///< (channels, frames)
    torch::Tensor base;      ///< (3 * markers, frames): the starting fill, mm.
    torch::Tensor scale;     ///< (markers, frames): how far the model may move each point. 0 where measured.
};

ModelInput makeModelInput(const Sequence& masked, Base base);

/// Saved in model files: do not renumber.
enum class Architecture : std::int64_t {
    convolution = 0,  ///< Convolutions over time; markers are channels.
    attention = 1,    ///< A token per marker per 4 frames; attends over time, then over markers.
};

struct ModelConfig {
    std::int64_t markers = 0;
    std::int64_t width = 256;
    std::int64_t blocks = 8;
    Architecture architecture = Architecture::convolution;
    /// Frames per window when filling. Longer recordings are filled in overlapping windows
    /// of this length, which are blended. 0 fills the whole recording at once, which suits
    /// convolution; the cost of attention grows with the square of the length.
    std::int64_t window = 0;
    Base base = Base::combined;
    /// What the model was trained on. ModelFiller rejects recordings that differ, unless
    /// either side leaves these unset (empty, or 0).
    std::vector<std::string> markerNames;
    float frameRate = 0;
    /// Longest gap it was trained on, in frames. 0 if not known, as in older files.
    std::int64_t longestGap = 0;
};

class AttentionNetImpl;

/// Network that predicts a correction to a baseline fill. It learns what each marker is
/// from its position in the list, so marker order must be the same in every sequence.
/// Either architecture accepts sequences of any length.
class GapModelImpl : public torch::nn::Module {
public:
    explicit GapModelImpl(ModelConfig config);

    /// (batch, channels, frames) and (batch, markers, frames) to a correction in mm,
    /// (batch, 3 * markers, frames). An untrained model returns zero.
    torch::Tensor forward(const torch::Tensor& features, const torch::Tensor& scale);

    const ModelConfig& config() const { return config_; }

private:
    ModelConfig config_;
    torch::nn::Conv1d input_{nullptr}, output_{nullptr};
    torch::nn::ModuleList temporal_, norms_, widen_, narrow_;
    std::shared_ptr<AttentionNetImpl> attention_;  // Null for convolution.
};
TORCH_MODULE(GapModel);

void saveModel(const GapModel& model, const std::string& path);
/// Throws std::runtime_error if the file is not a model.
GapModel loadModel(const std::string& path);

/// Runs the model over (channels, frames) features and (markers, frames) scale, in blended
/// overlapping windows if the model has a window length. Returns the correction on the CPU.
torch::Tensor correctionFor(GapModel& model, const ModelInput& input, torch::Device device);

/// A GPU if there is one, otherwise the CPU.
torch::Device bestDevice();

/// Which gaps the model fills. The rest get its starting fill. It is decided once per gap,
/// so a fill never switches part-way. By default the model fills every gap.
struct ModelUse {
    double minMissing = 1;    ///< Markers missing during the gap, on average, counting its own.
    std::size_t maxGap = 0;   ///< Longest gap in frames. 0 for any length.
};

/// Where a model that starts from `blended` does better than `blended` alone: enough markers
/// missing, and gaps no longer than it was trained on. Other starting fills are weaker, so
/// models that start from them fill every gap. The limits come from one dataset of 53
/// markers: see "Rehearsal on public data" in PLAN.md.
ModelUse defaultUse(const ModelConfig& config);

class ModelFiller : public Filler {
public:
    ModelFiller(GapModel model, torch::Device device, ModelUse use = {});
    std::string name() const override { return "model"; }

protected:
    void predict(const Sequence& input, Sequence& output) const override;

private:
    mutable GapModel model_;  // Running a LibTorch module is not a const operation.
    torch::Device device_;
    ModelUse use_;
};

struct Batch {
    torch::Tensor features;  ///< (batch, channels, frames)
    torch::Tensor scale;     ///< (batch, markers, frames)
    torch::Tensor target;    ///< (batch, 3 * markers, frames): true position minus the starting fill, mm.
    torch::Tensor hidden;    ///< (batch, markers, frames): 1 for hidden points with a known true position.
    torch::Tensor known;     ///< (batch, markers, frames): 1 where the true position is known.

    Batch to(torch::Device device) const;
};

/// Random windows, every one as likely as any other, so long sequences give more of them. Each
/// is turned about the vertical axis and masked. The same arguments always give the same batch.
Batch makeBatch(const std::vector<Sequence>& sequences, std::size_t batchSize, std::size_t window,
                const MaskConfig& mask, Base base, std::uint64_t seed);

/// Mean position error over hidden points, plus `velocityWeight` times the mean error in
/// frame-to-frame movement over the steps that touch one. Both are in mm.
torch::Tensor gapLoss(const torch::Tensor& correction, const Batch& batch, double velocityWeight);

}  // namespace datafill
