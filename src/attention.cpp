#include "attention.hpp"

#include <cmath>
#include <stdexcept>

namespace datafill {
namespace {

constexpr std::int64_t kHeadWidth = 32;

/// Rotates pairs of channels by an angle proportional to time, so that the product of two
/// tokens depends on the time between them and not on where the window starts.
torch::Tensor rotate(const torch::Tensor& x, const torch::Tensor& cosine, const torch::Tensor& sine) {
    const std::int64_t half = x.size(-1) / 2;
    const torch::Tensor a = x.narrow(-1, 0, half), b = x.narrow(-1, half, half);
    return torch::cat({a * cosine - b * sine, a * sine + b * cosine}, -1);
}

}  // namespace

SelfAttentionImpl::SelfAttentionImpl(std::int64_t width, std::int64_t heads, bool rotary) : heads_(heads), rotary_(rotary) {
    project_ = register_module("project", torch::nn::Linear(width, width * 3));
    output_ = register_module("output", torch::nn::Linear(width, width));
}

torch::Tensor SelfAttentionImpl::forward(const torch::Tensor& x) {
    const std::int64_t batch = x.size(0), tokens = x.size(1), width = x.size(2), headWidth = width / heads_;
    // (3, batch, heads, tokens, headWidth)
    const torch::Tensor parts = project_->forward(x).reshape({batch, tokens, 3, heads_, headWidth}).permute({2, 0, 3, 1, 4});
    torch::Tensor query = parts[0], key = parts[1];
    if (rotary_) {
        // Wavelengths from about 6 to 3000 tokens.
        const std::int64_t half = headWidth / 2;
        const auto options = torch::TensorOptions().device(x.device()).dtype(x.dtype());
        const torch::Tensor rates = torch::exp(torch::arange(half, options) * (-std::log(500.0) / static_cast<double>(half)));
        const torch::Tensor angles = torch::arange(tokens, options).unsqueeze(1) * rates;
        const torch::Tensor cosine = angles.cos(), sine = angles.sin();
        query = rotate(query, cosine, sine);
        key = rotate(key, cosine, sine);
    }
    const torch::Tensor mixed =
        torch::scaled_dot_product_attention(query.contiguous(), key.contiguous(), parts[2].contiguous());
    return output_->forward(mixed.transpose(1, 2).reshape({batch, tokens, width}));
}

AttentionNetImpl::AttentionNetImpl(std::int64_t markers, std::int64_t tokenFeatures, std::int64_t width, std::int64_t blocks) {
    if (width % kHeadWidth != 0) {
        throw std::invalid_argument("the attention model's width must be a multiple of " + std::to_string(kHeadWidth));
    }
    const std::int64_t heads = width / kHeadWidth;
    using torch::nn::LayerNorm;
    using torch::nn::LayerNormOptions;
    using torch::nn::Linear;
    input_ = register_module("input", Linear(tokenFeatures * kPatch, width));
    identity_ = register_parameter("identity", torch::randn({markers, 1, width}) * 0.02);
    maskToken_ = register_parameter("mask_token", torch::randn({width}) * 0.02);
    register_module("temporal", temporal_);
    register_module("spatial", spatial_);
    register_module("temporal_norms", temporalNorms_);
    register_module("spatial_norms", spatialNorms_);
    register_module("mlp_norms", mlpNorms_);
    register_module("widen", widen_);
    register_module("narrow", narrow_);
    for (std::int64_t i = 0; i < blocks; ++i) {
        temporal_->push_back(SelfAttention(width, heads, true));
        spatial_->push_back(SelfAttention(width, heads, false));
        temporalNorms_->push_back(LayerNorm(LayerNormOptions({width})));
        spatialNorms_->push_back(LayerNorm(LayerNormOptions({width})));
        mlpNorms_->push_back(LayerNorm(LayerNormOptions({width})));
        widen_->push_back(Linear(width, width * 2));
        narrow_->push_back(Linear(width * 2, width));
    }
    outputNorm_ = register_module("output_norm", LayerNorm(LayerNormOptions({width})));
    output_ = register_module("output", Linear(width, 3 * kPatch));
    torch::NoGradGuard noGrad;
    output_->weight.zero_();
    output_->bias.zero_();
}

torch::Tensor AttentionNetImpl::forward(const torch::Tensor& tokens, const torch::Tensor& missing) {
    const std::int64_t batch = tokens.size(0), markers = tokens.size(1), allFrames = tokens.size(2);
    const std::int64_t frames = (allFrames + kPatch - 1) / kPatch;  // From here on, a frame is a patch.
    torch::Tensor padded = tokens, flags = missing;
    if (const std::int64_t extra = frames * kPatch - allFrames; extra > 0) {
        const auto extend = [&](const torch::Tensor& t) {
            return torch::cat({t, t.narrow(2, allFrames - 1, 1).repeat_interleave(extra, 2)}, 2);
        };
        padded = extend(tokens);
        flags = extend(missing);
    }
    const torch::Tensor missingShare = flags.reshape({batch, markers, frames, kPatch}).mean(3, true);
    torch::Tensor x = input_->forward(padded.reshape({batch, markers, frames, kPatch * tokens.size(3)})) + identity_ +
                      missingShare * maskToken_;
    const std::int64_t width = x.size(-1);
    for (std::size_t i = 0; i < temporal_->size(); ++i) {
        torch::Tensor y = temporalNorms_->at<torch::nn::LayerNormImpl>(i).forward(x);
        y = temporal_->at<SelfAttentionImpl>(i).forward(y.reshape({batch * markers, frames, width}));
        x = x + y.reshape({batch, markers, frames, width});

        y = spatialNorms_->at<torch::nn::LayerNormImpl>(i).forward(x).transpose(1, 2);
        y = spatial_->at<SelfAttentionImpl>(i).forward(y.reshape({batch * frames, markers, width}));
        x = x + y.reshape({batch, frames, markers, width}).transpose(1, 2);

        y = mlpNorms_->at<torch::nn::LayerNormImpl>(i).forward(x);
        x = x + narrow_->at<torch::nn::LinearImpl>(i).forward(torch::gelu(widen_->at<torch::nn::LinearImpl>(i).forward(y)));
    }
    return output_->forward(outputNorm_->forward(x))
        .reshape({batch, markers, frames * kPatch, 3})
        .narrow(2, 0, allFrames);
}

}  // namespace datafill
