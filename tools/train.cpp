// Trains the gap-filling model on synthetic data and compares it with the baselines.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <future>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/baselines.hpp"
#include "datafill/evaluator.hpp"
#include "datafill/model.hpp"
#include "datafill/random.hpp"
#include "datafill/synthetic.hpp"
#include "options.hpp"

namespace {

constexpr const char* kUsage =
    "Usage: datafill_train --out FILE [options]\n"
    "  --out FILE        where to write the trained model\n"
    "  --steps N         training steps (default 6000)\n"
    "  --sequences N     synthetic training sequences (default 400)\n"
    "  --batch N         windows per step (default 32)\n"
    "  --window N        frames per window (default 192)\n"
    "  --width N         model channels (default 256)\n"
    "  --blocks N        model layers (default 8)\n"
    "  --base NAME       fill the model corrects: linear or combined (default combined)\n"
    "  --rate F          peak learning rate (default 0.001)\n"
    "  --velocity F      weight of the velocity loss (default 5)\n"
    "  --max-gap N       longest gap in frames (default 60)\n"
    "  --fraction F      share of points to hide (default 0.1)\n"
    "  --seed N          seed for data, weights and gaps (default 1000)\n"
    "  --validation S    'held-out' sequences, or 'training' to check that the model can\n"
    "                    overfit (default held-out)\n"
    "  --report-every N  steps between validation reports (default 1000)\n";

/// Serves sequences already in memory.
class MemorySource : public datafill::SequenceSource {
public:
    explicit MemorySource(std::vector<datafill::Sequence> sequences) : sequences_(std::move(sequences)) {}
    std::size_t size() const override { return sequences_.size(); }
    datafill::Sequence load(std::size_t index) const override { return sequences_.at(index); }

private:
    std::vector<datafill::Sequence> sequences_;
};

int run(int argc, char** argv) {
    using namespace datafill;
    std::string out, validation = "held-out";
    std::size_t steps = 6000, batchSize = 32, window = 192, reportEvery = 1000;
    double rate = 1e-3, velocityWeight = 5;
    std::uint64_t seed = 1000;
    SyntheticConfig synthetic;
    synthetic.sequences = 400;
    ModelConfig config;
    MaskConfig mask;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--out") out = value;
        else if (option == "--steps") steps = parseInteger<std::size_t>(option, value);
        else if (option == "--sequences") synthetic.sequences = parseInteger<std::size_t>(option, value);
        else if (option == "--batch") batchSize = parseInteger<std::size_t>(option, value);
        else if (option == "--window") window = parseInteger<std::size_t>(option, value);
        else if (option == "--width") config.width = parseInteger<std::int64_t>(option, value);
        else if (option == "--blocks") config.blocks = parseInteger<std::int64_t>(option, value);
        else if (option == "--base") {
            const std::string name = value;
            if (name == "linear") config.base = Base::linear;
            else if (name == "combined") config.base = Base::combined;
            else throw std::invalid_argument("bad value for --base");
        }
        else if (option == "--rate") rate = parseReal(option, value);
        else if (option == "--velocity") velocityWeight = parseReal(option, value);
        else if (option == "--max-gap") mask.maxGap = parseInteger<std::size_t>(option, value);
        else if (option == "--fraction") mask.targetFraction = parseReal(option, value);
        else if (option == "--seed") seed = parseInteger<std::uint64_t>(option, value);
        else if (option == "--validation") validation = value;
        else if (option == "--report-every") reportEvery = parseInteger<std::size_t>(option, value);
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (out.empty()) throw std::invalid_argument("--out is required");
    if (validation != "held-out" && validation != "training") throw std::invalid_argument("bad value for --validation");
    if (steps == 0 || batchSize == 0 || reportEvery == 0) throw std::invalid_argument("counts must be at least 1");

    // Independent seeds, so no validation body or motion is ever trained on.
    synthetic.seed = deriveSeed(seed, 0);
    std::vector<Sequence> training;
    const SyntheticSource trainingSource(synthetic);
    for (std::size_t i = 0; i < trainingSource.size(); ++i) training.push_back(trainingSource.load(i));
    std::vector<Sequence> checks;
    if (validation == "training") {
        checks.assign(training.begin(), training.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(8, training.size())));
    } else {
        SyntheticConfig other = synthetic;
        other.seed = deriveSeed(seed, 1);
        other.sequences = 8;
        const SyntheticSource source(other);
        for (std::size_t i = 0; i < source.size(); ++i) checks.push_back(source.load(i));
    }
    const MemorySource checkSource(std::move(checks));

    torch::manual_seed(seed);
    config.markers = static_cast<std::int64_t>(training.front().markers());
    const torch::Device device = bestDevice();
    GapModel model(config);
    model->to(device);
    torch::optim::AdamW optimizer(model->parameters(), torch::optim::AdamWOptions(rate).weight_decay(0.01));
    std::int64_t parameters = 0;
    for (const auto& p : model->parameters()) parameters += p.numel();
    std::printf("%lld parameters, %zu sequences, on %s, validating on %s sequences\n", static_cast<long long>(parameters),
                training.size(), device.str().c_str(), validation.c_str());

    const auto prepare = [&](std::size_t step) {
        return std::async(std::launch::async, [&, step] {
            return makeBatch(training, batchSize, window, mask, config.base, deriveSeed(deriveSeed(seed, 2), step));
        });
    };
    const auto begin = std::chrono::steady_clock::now();
    const std::size_t warmup = std::max<std::size_t>(1, std::min<std::size_t>(200, steps / 10));
    std::future<Batch> next = prepare(0);
    torch::Tensor lossSum = torch::zeros({}, device);
    std::size_t lossCount = 0;
    for (std::size_t step = 0; step < steps; ++step) {
        const Batch batch = next.get().to(device);
        if (step + 1 < steps) next = prepare(step + 1);

        // Warm up, then decay along a half cosine.
        const double ramp = std::min(1.0, static_cast<double>(step + 1) / static_cast<double>(warmup));
        const double progress = static_cast<double>(step) / static_cast<double>(steps);
        const double current = rate * ramp * (0.01 + 0.99 * 0.5 * (1 + std::cos(std::numbers::pi * progress)));
        for (auto& group : optimizer.param_groups()) {
            static_cast<torch::optim::AdamWOptions&>(group.options()).lr(current);
        }

        optimizer.zero_grad();
        const torch::Tensor loss = gapLoss(model->forward(batch.features, batch.scale), batch, velocityWeight);
        loss.backward();
        torch::nn::utils::clip_grad_norm_(model->parameters(), 1.0);
        optimizer.step();
        lossSum += loss.detach();
        ++lossCount;

        if ((step + 1) % reportEvery == 0 || step + 1 == steps) {
            const double averageLoss = lossSum.item<double>() / static_cast<double>(lossCount);
            if (!std::isfinite(averageLoss)) throw std::runtime_error("training diverged");
            const Report report = evaluate(checkSource, ModelFiller(model, device), mask, deriveSeed(seed, 3));
            model->train();
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            std::printf("step %6zu  loss %8.3f  validation %7.2f mm  %6.0f s\n", step + 1, averageLoss,
                        mean(report.overall.position), seconds);
            std::fflush(stdout);
            lossSum.zero_();
            lossCount = 0;
            saveModel(model, out);
        }
    }

    std::vector<Report> reports;
    const LinearFiller linear;
    const CubicFiller cubic;
    const CombinedFiller combined;
    const ModelFiller trained(model, device);
    for (const Filler* filler : std::initializer_list<const Filler*>{&linear, &cubic, &combined, &trained}) {
        reports.push_back(evaluate(checkSource, *filler, mask, deriveSeed(seed, 3)));
    }
    std::printf("\nSaved %s\n\n%s", out.c_str(), formatComparison(reports).c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
