#include "datafill/model.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "attention.hpp"
#include "datafill/baselines.hpp"
#include "datafill/random.hpp"

namespace datafill {
namespace {

/// Per marker: position (3), validity, scale, movement since the last frame (3).
/// Shared: movement of the body centre (3).
///
/// Movement repeats what the positions say, but at a scale where it can be seen: the
/// curvature that decides how to fill a gap is around 1 mm per frame, which is lost in
/// positions that span the whole body.
std::int64_t channelCount(std::int64_t markers) { return markers * 8 + 3; }

constexpr float kPositionUnitMm = 500;
constexpr float kVelocityUnitMm = 10;  // Per frame.
constexpr float kLargestScale = 100;

/// Size of correction to allow `before` and `after` frames from the measured points on
/// either side. Sized for linear interpolation: under constant acceleration the error is
/// proportional to before * after, so this keeps the network's own output at a similar
/// size for short and long gaps. It levels off because real motion does not keep accelerating.
float correctionScale(float before, float after) {
    const float product = before * after;
    return product / (1 + product / kLargestScale);
}

/// Copies `frames` frames from `start`, turned about the vertical (Y) axis.
Sequence cropAndTurn(const Sequence& source, std::size_t start, std::size_t frames, double radians) {
    const auto c = static_cast<float>(std::cos(radians)), s = static_cast<float>(std::sin(radians));
    Sequence window(frames, source.markers(), source.frameRate());
    for (std::size_t t = 0; t < frames; ++t) {
        for (std::size_t m = 0; m < source.markers(); ++m) {
            if (!source.valid(start + t, m)) continue;
            const Vec3 p = source.point(start + t, m);
            window.setPoint(t, m, {c * p.x + s * p.z, p.y, c * p.z - s * p.x});
        }
    }
    return window;
}

Sequence startingFill(const Sequence& masked, Base base) {
    switch (base) {
        case Base::linear: return LinearFiller().fill(masked);
        case Base::combined: return CombinedFiller().fill(masked);
        case Base::blended: return BlendedFiller().fill(masked);
    }
    throw std::invalid_argument("unknown starting fill");
}

}  // namespace

ModelInput makeModelInput(const Sequence& masked, Base startFrom) {
    const auto frames = static_cast<std::int64_t>(masked.frames());
    const auto markers = static_cast<std::int64_t>(masked.markers());
    const Sequence start = startingFill(masked, startFrom);

    ModelInput input;
    input.features = torch::zeros({channelCount(markers), frames});
    input.base = torch::zeros({markers * 3, frames});
    input.scale = torch::zeros({markers, frames});
    float* features = input.features.data_ptr<float>();
    float* base = input.base.data_ptr<float>();
    float* scale = input.scale.data_ptr<float>();

    for (std::int64_t m = 0; m < markers; ++m) {
        const auto marker = static_cast<std::size_t>(m);
        for (const Gap& gap : findGaps(masked, marker)) {
            const bool hasBefore = gap.begin > 0, hasAfter = gap.end < masked.frames();
            if (!hasBefore && !hasAfter) continue;  // Never measured: nothing to correct.
            constexpr float kFarAway = 16;          // Frames to assume on a side with no measured point.
            for (std::size_t t = gap.begin; t < gap.end; ++t) {
                const float before = hasBefore ? static_cast<float>(t + 1 - gap.begin) : kFarAway;
                const float after = hasAfter ? static_cast<float>(gap.end - t) : kFarAway;
                scale[m * frames + static_cast<std::int64_t>(t)] = correctionScale(before, after);
            }
        }
    }

    Vec3 previousCentre;
    for (std::int64_t t = 0; t < frames; ++t) {
        const auto frame = static_cast<std::size_t>(t);
        Vec3 sum;
        float count = 0;
        for (std::size_t m = 0; m < masked.markers(); ++m) {
            if (!start.valid(frame, m)) continue;
            sum = sum + start.point(frame, m);
            ++count;
        }
        const Vec3 centre = sum * (count > 0 ? 1 / count : 0);
        for (std::int64_t m = 0; m < markers; ++m) {
            const auto marker = static_cast<std::size_t>(m);
            if (!start.valid(frame, marker)) continue;
            const Vec3 p = start.point(frame, marker);
            const Vec3 local = (p - centre) * (1 / kPositionUnitMm);
            const float world[] = {p.x, p.y, p.z}, relative[] = {local.x, local.y, local.z};
            for (std::int64_t axis = 0; axis < 3; ++axis) {
                base[(m * 3 + axis) * frames + t] = world[axis];
                features[(m * 3 + axis) * frames + t] = relative[axis];
            }
            features[(markers * 3 + m) * frames + t] = masked.valid(frame, marker) ? 1.0f : 0.0f;
            features[(markers * 4 + m) * frames + t] = scale[m * frames + t] / kLargestScale;
            if (t > 0) {
                const Vec3 step = (p - start.point(frame - 1, marker)) * (1 / kVelocityUnitMm);
                const float movement[] = {step.x, step.y, step.z};
                for (std::int64_t axis = 0; axis < 3; ++axis) {
                    features[(markers * 5 + m * 3 + axis) * frames + t] = movement[axis];
                }
            }
        }
        const Vec3 moved = (t > 0 ? centre - previousCentre : Vec3{}) * (1 / kVelocityUnitMm);
        const float movement[] = {moved.x, moved.y, moved.z};
        for (std::int64_t axis = 0; axis < 3; ++axis) {
            features[(markers * 8 + axis) * frames + t] = movement[axis];
        }
        previousCentre = centre;
    }
    return input;
}

GapModelImpl::GapModelImpl(ModelConfig config) : config_(config) {
    if (config.markers < 1 || config.width < 1 || config.blocks < 1) {
        throw std::invalid_argument("model needs at least one marker, channel and block");
    }
    if (config.window < 0) throw std::invalid_argument("the model's window cannot be negative");
    if (config.architecture == Architecture::attention) {
        attention_ = register_module("attention",
                                     std::make_shared<AttentionNetImpl>(config.markers, 11, config.width, config.blocks));
        return;
    }
    using torch::nn::Conv1d;
    using torch::nn::Conv1dOptions;
    input_ = register_module("input", Conv1d(Conv1dOptions(channelCount(config.markers), config.width, 1)));
    register_module("norms", norms_);
    register_module("temporal", temporal_);
    register_module("widen", widen_);
    register_module("narrow", narrow_);
    constexpr std::int64_t kDilations[] = {1, 2, 4, 8, 16, 32};
    for (std::int64_t i = 0; i < config.blocks; ++i) {
        const std::int64_t dilation = kDilations[i % 6];
        norms_->push_back(torch::nn::LayerNorm(torch::nn::LayerNormOptions({config.width})));
        temporal_->push_back(
            Conv1d(Conv1dOptions(config.width, config.width, 7).padding(3 * dilation).dilation(dilation).groups(config.width)));
        widen_->push_back(Conv1d(Conv1dOptions(config.width, config.width * 2, 1)));
        narrow_->push_back(Conv1d(Conv1dOptions(config.width * 2, config.width, 1)));
    }
    output_ = register_module("output", Conv1d(Conv1dOptions(config.width, config.markers * 3, 1)));
    torch::NoGradGuard noGrad;
    output_->weight.zero_();
    output_->bias.zero_();
}

torch::Tensor GapModelImpl::forward(const torch::Tensor& features, const torch::Tensor& scale) {
    if (attention_) {
        // Regroup the channels by marker, and give every marker the shared ones.
        const std::int64_t batch = features.size(0), markers = config_.markers, frames = features.size(2);
        const auto perAxis = [&](std::int64_t first) {
            return features.narrow(1, first, markers * 3).reshape({batch, markers, 3, frames});
        };
        const auto perMarker = [&](std::int64_t first) { return features.narrow(1, first, markers).unsqueeze(2); };
        const torch::Tensor valid = perMarker(markers * 3);
        const torch::Tensor shared = features.narrow(1, markers * 8, 3).unsqueeze(1).expand({batch, markers, 3, frames});
        const torch::Tensor tokens =
            torch::cat({perAxis(0), valid, perMarker(markers * 4), perAxis(markers * 5), shared}, 2).transpose(2, 3);
        const torch::Tensor out = attention_->forward(tokens, 1 - valid.squeeze(2));
        return out.transpose(2, 3).reshape({batch, markers * 3, frames}) * scale.repeat_interleave(3, 1);
    }
    torch::Tensor x = input_->forward(features);
    for (std::size_t i = 0; i < norms_->size(); ++i) {
        // Normalise each frame on its own, so results do not depend on sequence length.
        torch::Tensor y = temporal_->at<torch::nn::Conv1dImpl>(i).forward(x);
        y = norms_->at<torch::nn::LayerNormImpl>(i).forward(y.transpose(1, 2)).transpose(1, 2);
        y = torch::gelu(widen_->at<torch::nn::Conv1dImpl>(i).forward(y));
        x = x + narrow_->at<torch::nn::Conv1dImpl>(i).forward(y);
    }
    return output_->forward(x) * scale.repeat_interleave(3, 1);
}

void saveModel(const GapModel& model, const std::string& path) {
    torch::serialize::OutputArchive archive;
    const ModelConfig& c = model->config();
    archive.write("config", torch::tensor({c.markers, c.width, c.blocks, static_cast<std::int64_t>(c.base),
                                           static_cast<std::int64_t>(c.architecture), c.window}, torch::kInt64));
    std::string names;
    for (const std::string& name : c.markerNames) names += name + '\n';
    archive.write("marker_names", c10::IValue(names));
    archive.write("frame_rate", c10::IValue(static_cast<double>(c.frameRate)));
    archive.write("longest_gap", c10::IValue(c.longestGap));
    torch::serialize::OutputArchive weights;
    model->save(weights);
    archive.write("weights", weights);
    archive.save_to(path);
}

GapModel loadModel(const std::string& path) try {
    if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("no such model file: " + path);
    torch::serialize::InputArchive archive;
    archive.load_from(path, torch::kCPU);
    torch::Tensor values;
    archive.read("config", values);
    ModelConfig config;
    config.markers = values[0].item<std::int64_t>();
    config.width = values[1].item<std::int64_t>();
    config.blocks = values[2].item<std::int64_t>();
    // Files from before the starting fill was a setting always used linear.
    const std::int64_t base = values.numel() > 3 ? values[3].item<std::int64_t>() : 0;
    if (base < 0 || base > 2) throw std::runtime_error("the model file uses an unknown starting fill");
    config.base = static_cast<Base>(base);
    if (values.numel() > 5) {
        const std::int64_t architecture = values[4].item<std::int64_t>();
        if (architecture != 0 && architecture != 1) throw std::runtime_error("the model file uses an unknown architecture");
        config.architecture = static_cast<Architecture>(architecture);
        config.window = values[5].item<std::int64_t>();
    }
    // Also missing from older files.
    c10::IValue names, frameRate, longestGap;
    if (archive.try_read("marker_names", names)) {
        std::istringstream lines(names.toStringRef());
        for (std::string name; std::getline(lines, name);) config.markerNames.push_back(name);
    }
    if (archive.try_read("frame_rate", frameRate)) config.frameRate = static_cast<float>(frameRate.toDouble());
    if (archive.try_read("longest_gap", longestGap)) {
        config.longestGap = longestGap.toInt();
        if (config.longestGap < 0) throw std::runtime_error("the model file has a negative gap length");
    }
    GapModel model(config);
    torch::serialize::InputArchive weights;
    archive.read("weights", weights);
    model->load(weights);
    return model;
} catch (const c10::Error&) {
    throw std::runtime_error(path + " is not a model saved by datafill_train");
}

torch::Tensor correctionFor(GapModel& model, const ModelInput& input, torch::Device device) {
    torch::NoGradGuard noGrad;
    const std::int64_t frames = input.features.size(1), window = model->config().window;
    if (window == 0 || frames <= window) {
        return model->forward(input.features.unsqueeze(0).to(device), input.scale.unsqueeze(0).to(device))
            .squeeze(0)
            .to(torch::kCPU);
    }
    // Windows overlap by half, and the last one is moved back to end on the last frame.
    std::vector<std::int64_t> starts;
    const std::int64_t stride = std::max<std::int64_t>(1, window / 2);
    for (std::int64_t start = 0; start + window < frames; start += stride) starts.push_back(start);
    starts.push_back(frames - window);
    // Trust each window most in its middle, where it sees furthest both ways.
    const torch::Tensor ramp = torch::arange(1, window + 1, torch::kFloat32);
    const torch::Tensor weight = torch::minimum(ramp, ramp.flip(0));

    torch::Tensor sum = torch::zeros({input.scale.size(0) * 3, frames}), total = torch::zeros({frames});
    constexpr std::size_t kWindowsAtOnce = 8;  // Limits memory use on long recordings.
    for (std::size_t first = 0; first < starts.size(); first += kWindowsAtOnce) {
        const std::size_t last = std::min(starts.size(), first + kWindowsAtOnce);
        std::vector<torch::Tensor> features, scale;
        for (std::size_t i = first; i < last; ++i) {
            features.push_back(input.features.narrow(1, starts[i], window));
            scale.push_back(input.scale.narrow(1, starts[i], window));
        }
        const torch::Tensor out =
            model->forward(torch::stack(features).to(device), torch::stack(scale).to(device)).to(torch::kCPU);
        for (std::size_t i = first; i < last; ++i) {
            sum.narrow(1, starts[i], window) += out[static_cast<std::int64_t>(i - first)] * weight;
            total.narrow(0, starts[i], window) += weight;
        }
    }
    return sum / total;
}

torch::Device bestDevice() {
    if (torch::cuda::is_available()) return torch::kCUDA;
    if (torch::mps::is_available()) return torch::kMPS;
    return torch::kCPU;
}

ModelUse defaultUse(const ModelConfig& config) {
    if (config.base != Base::blended) return {};
    return {5, static_cast<std::size_t>(config.longestGap)};
}

ModelFiller::ModelFiller(GapModel model, torch::Device device, ModelUse use)
    : model_(std::move(model)), device_(device), use_(use) {
    model_->to(device_);
    model_->eval();
}

void ModelFiller::predict(const Sequence& input, Sequence& output) const {
    if (static_cast<std::int64_t>(input.markers()) != model_->config().markers) {
        throw std::invalid_argument("the model was trained for " + std::to_string(model_->config().markers) +
                                    " markers, but the sequence has " + std::to_string(input.markers()));
    }
    const ModelConfig& config = model_->config();
    if (!config.markerNames.empty() && !input.markerNames.empty() && config.markerNames != input.markerNames) {
        throw std::invalid_argument("the recording's markers are not those the model was trained on, in the same order");
    }
    if (config.frameRate > 0 && config.frameRate != input.frameRate()) {
        throw std::invalid_argument("the model was trained at " + std::to_string(config.frameRate) +
                                    " frames per second, but the recording has " + std::to_string(input.frameRate()));
    }
    const std::size_t frames = input.frames();
    std::vector<std::vector<Gap>> gaps(input.markers());
    std::vector<std::size_t> missing(frames, 0);  // Leaves out markers never measured: they are not in the recording.
    for (std::size_t m = 0; m < input.markers(); ++m) {
        gaps[m] = findGaps(input, m);
        if (!gaps[m].empty() && gaps[m].front().end - gaps[m].front().begin == frames) gaps[m].clear();
        for (const Gap& gap : gaps[m]) {
            for (std::size_t t = gap.begin; t < gap.end; ++t) ++missing[t];
        }
    }
    const auto needsModel = [&](const Gap& gap) {
        const std::size_t length = gap.end - gap.begin;
        if (use_.maxGap > 0 && length > use_.maxGap) return false;
        std::size_t total = 0;
        for (std::size_t t = gap.begin; t < gap.end; ++t) total += missing[t];
        return static_cast<double>(total) >= use_.minMissing * static_cast<double>(length);
    };

    const ModelInput in = makeModelInput(input, config.base);
    const float* base = in.base.data_ptr<float>();
    torch::Tensor corrected;  // Left empty until a gap needs it: running the model is slow.
    for (std::size_t m = 0; m < input.markers(); ++m) {
        for (const Gap& gap : gaps[m]) {
            const float* p = base;
            if (needsModel(gap)) {
                if (!corrected.defined()) corrected = (in.base + correctionFor(model_, in, device_)).contiguous();
                p = corrected.data_ptr<float>();
            }
            for (std::size_t t = gap.begin; t < gap.end; ++t) {
                output.setPoint(t, m, {p[m * 3 * frames + t], p[(m * 3 + 1) * frames + t], p[(m * 3 + 2) * frames + t]});
            }
        }
    }
}

Batch Batch::to(torch::Device device) const {
    return {features.to(device), scale.to(device), target.to(device), hidden.to(device), known.to(device)};
}

Batch makeBatch(const std::vector<Sequence>& sequences, std::size_t batchSize, std::size_t window,
                const MaskConfig& mask, Base base, std::uint64_t seed) {
    if (sequences.empty()) throw std::invalid_argument("no training sequences");
    const std::size_t markers = sequences.front().markers();
    for (const Sequence& s : sequences) {
        if (s.markers() != markers) throw std::invalid_argument("training sequences must have the same markers");
        if (s.frames() < window) throw std::invalid_argument("a training sequence is shorter than the window");
    }
    // Where each sequence's windows end in a list of every possible window.
    std::vector<std::size_t> windowsUpTo;
    for (const Sequence& s : sequences) {
        windowsUpTo.push_back((windowsUpTo.empty() ? 0 : windowsUpTo.back()) + s.frames() - window + 1);
    }

    struct Item {
        ModelInput input;
        torch::Tensor target, hidden, known;
    };
    std::vector<Item> items(batchSize);
    const auto frames = static_cast<std::int64_t>(window), rows = static_cast<std::int64_t>(markers);
    at::parallel_for(0, static_cast<std::int64_t>(batchSize), 1, [&](std::int64_t first, std::int64_t last) {
        for (std::int64_t i = first; i < last; ++i) {
            Random random(deriveSeed(seed, static_cast<std::uint64_t>(i)));
            const auto chosen = std::upper_bound(windowsUpTo.begin(), windowsUpTo.end(), random.integer(0, windowsUpTo.back() - 1));
            const Sequence& source = sequences[static_cast<std::size_t>(chosen - windowsUpTo.begin())];
            const std::size_t start = random.integer(0, source.frames() - window);
            const Sequence truth = cropAndTurn(source, start, window, random.uniform(0, 2 * std::numbers::pi));
            const Sequence masked = hidePoints(truth, mask, deriveSeed(deriveSeed(seed, static_cast<std::uint64_t>(i)), 0));

            Item& item = items[static_cast<std::size_t>(i)];
            item.input = makeModelInput(masked, base);
            item.target = torch::zeros({rows * 3, frames});
            item.hidden = torch::zeros({rows, frames});
            item.known = torch::zeros({rows, frames});
            const float* fill = item.input.base.data_ptr<float>();
            const float* scale = item.input.scale.data_ptr<float>();
            float* target = item.target.data_ptr<float>();
            float* hidden = item.hidden.data_ptr<float>();
            float* known = item.known.data_ptr<float>();
            for (std::size_t m = 0; m < markers; ++m) {
                for (std::size_t t = 0; t < window; ++t) {
                    const std::size_t at = m * window + t;
                    if (!truth.valid(t, m)) continue;
                    if (masked.valid(t, m)) {
                        known[at] = 1;
                        continue;
                    }
                    if (scale[at] == 0) continue;  // Never measured in this window, so not fillable.
                    known[at] = hidden[at] = 1;
                    const Vec3 p = truth.point(t, m);
                    const float position[] = {p.x, p.y, p.z};
                    for (std::size_t axis = 0; axis < 3; ++axis) {
                        const std::size_t row = (m * 3 + axis) * window + t;
                        target[row] = position[axis] - fill[row];
                    }
                }
            }
        }
    });

    std::vector<torch::Tensor> features, scale, target, hidden, known;
    for (const Item& item : items) {
        features.push_back(item.input.features);
        scale.push_back(item.input.scale);
        target.push_back(item.target);
        hidden.push_back(item.hidden);
        known.push_back(item.known);
    }
    return {torch::stack(features), torch::stack(scale), torch::stack(target), torch::stack(hidden), torch::stack(known)};
}

torch::Tensor gapLoss(const torch::Tensor& correction, const Batch& batch, double velocityWeight) {
    using torch::indexing::None;
    using torch::indexing::Slice;
    const std::int64_t size = batch.hidden.size(0), markers = batch.hidden.size(1), frames = batch.hidden.size(2);
    // Measured points carry no error: their target and scale are both zero.
    const torch::Tensor error = (correction - batch.target).reshape({size, markers, 3, frames});
    // The small constant keeps the gradient finite at zero error.
    const auto distance = [](const torch::Tensor& e) { return torch::sqrt(e.square().sum(2) + 1e-4); };

    const torch::Tensor position = (distance(error) * batch.hidden).sum() / batch.hidden.sum().clamp_min(1);

    const Slice earlier(None, -1), later(1, None);
    const auto at = [](const torch::Tensor& x, const Slice& s) { return x.index({"...", s}); };
    const torch::Tensor touches = torch::maximum(at(batch.hidden, earlier), at(batch.hidden, later)) *
                                  at(batch.known, earlier) * at(batch.known, later);
    const torch::Tensor step = at(error, later) - at(error, earlier);
    const torch::Tensor velocity = (distance(step) * touches).sum() / touches.sum().clamp_min(1);
    return position + velocityWeight * velocity;
}

}  // namespace datafill
