#pragma once

#include <torch/torch.h>

#include <cstdint>

namespace datafill {

/// Attention along the second-to-last dimension of (batch, tokens, width).
class SelfAttentionImpl : public torch::nn::Module {
public:
    /// With `rotary`, tokens are compared by how far apart they are in time. Without it,
    /// their order does not matter.
    SelfAttentionImpl(std::int64_t width, std::int64_t heads, bool rotary);
    torch::Tensor forward(const torch::Tensor& x);

private:
    std::int64_t heads_;
    bool rotary_;
    torch::nn::Linear project_{nullptr}, output_{nullptr};
};
TORCH_MODULE(SelfAttention);

constexpr std::int64_t kPatch = 4;  ///< Frames per token.

/// One token per marker per kPatch frames. Each block attends across time within a marker,
/// then across markers within the same frames. One token per frame needs four times the
/// memory, about 12 GB to train on 16 windows of 192 frames.
///
/// Missing markers take part like any other, flagged by a learned mask token. Excluding
/// them would stop them sharing information, and gives NaN when a whole frame is missing.
class AttentionNetImpl : public torch::nn::Module {
public:
    AttentionNetImpl(std::int64_t markers, std::int64_t tokenFeatures, std::int64_t width, std::int64_t blocks);

    /// `tokens` is (batch, markers, frames, features) and `missing` is (batch, markers,
    /// frames), 1 where missing. Returns (batch, markers, frames, 3); zero if untrained.
    torch::Tensor forward(const torch::Tensor& tokens, const torch::Tensor& missing);

private:
    torch::nn::Linear input_{nullptr}, output_{nullptr};
    torch::nn::LayerNorm outputNorm_{nullptr};
    torch::Tensor identity_, maskToken_;
    torch::nn::ModuleList temporal_, spatial_, temporalNorms_, spatialNorms_, mlpNorms_, widen_, narrow_;
};
TORCH_MODULE(AttentionNet);

}  // namespace datafill
