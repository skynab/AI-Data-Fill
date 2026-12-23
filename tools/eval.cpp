// Scores the gap-filling methods on synthetic data or a dataset.

#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/baselines.hpp"
#include "datafill/dataset.hpp"
#include "datafill/evaluator.hpp"
#include "datafill/synthetic.hpp"
#include "options.hpp"
#ifdef DATAFILL_WITH_MODEL
#include "datafill/model.hpp"
#endif

namespace {

constexpr const char* kUsage =
    "Usage: datafill_eval [options]\n"
    "  --method NAME   show one method in detail: hold, linear, cubic, rigid, pca, weighted,\n"
    "                  combined, neighbour, blended or model (default: compare them all)\n"
    "  --model FILE    include a trained model (needs a build with DATAFILL_BUILD_MODEL)\n"
    "  --model-from N  use the model only in gaps with at least N markers missing on average,\n"
    "                  and its starting fill in the rest; 1 uses it for every gap (default 5\n"
    "                  for models that start from blended, otherwise 1)\n"
    "  --model-up-to N use the model only in gaps of up to N frames, and its starting fill in\n"
    "                  longer ones; 0 for any length (default the longest it was trained on\n"
    "                  for models that start from blended, otherwise 0)\n"
    "  --data DIR      score on a dataset instead of synthetic motion\n"
    "  --split NAME    part of the dataset to use: training, validation or test\n"
    "                  (default validation; keep test for final results)\n"
    "  --sequences N   number of synthetic sequences (default 20)\n"
    "  --frames N      frames per sequence (default 1000)\n"
    "  --max-gap N     longest gap in frames (default 60)\n"
    "  --fraction F    share of points to hide (default 0.1)\n"
    "  --gaps-from DIR copy the gaps in these raw recordings, which need the same markers,\n"
    "                  instead of making them up\n"
    "  --seed N        seed for the motion and the gaps (default 1)\n";

int run(int argc, char** argv) {
    using namespace datafill;
    SyntheticConfig synthetic;
    MaskConfig mask;
    std::string method, modelPath, data, gapsFrom;
    std::optional<double> modelFrom;
    std::optional<std::size_t> modelUpTo;
    Split split = Split::validation;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--method") method = value;
        else if (option == "--model") modelPath = value;
        else if (option == "--model-from") modelFrom = parseReal(option, value);
        else if (option == "--model-up-to") modelUpTo = parseInteger<std::size_t>(option, value);
        else if (option == "--data") data = value;
        else if (option == "--gaps-from") gapsFrom = value;
        else if (option == "--split") split = parseSplit(value);
        else if (option == "--sequences") synthetic.sequences = parseInteger<std::size_t>(option, value);
        else if (option == "--frames") synthetic.frames = parseInteger<std::size_t>(option, value);
        else if (option == "--max-gap") mask.maxGap = parseInteger<std::size_t>(option, value);
        else if (option == "--fraction") mask.targetFraction = parseReal(option, value);
        else if (option == "--seed") synthetic.seed = parseInteger<std::uint64_t>(option, value);
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if ((modelFrom || modelUpTo) && modelPath.empty()) {
        throw std::invalid_argument("--model-from and --model-up-to need --model");
    }
    if (synthetic.sequences == 0) throw std::invalid_argument("--sequences must be at least 1");

    std::vector<std::unique_ptr<Filler>> fillers = allBaselines();
    if (!modelPath.empty()) {
#ifdef DATAFILL_WITH_MODEL
        GapModel model = loadModel(modelPath);
        const ModelConfig& config = model->config();
        if (config.base == Base::blended && config.longestGap == 0 && !modelUpTo) {
            std::fprintf(stderr, "note: this model does not say how long a gap it was trained on, so it is used for any\n"
                                 "length; if you know, give --model-up-to\n");
        }
        ModelUse use = defaultUse(config);
        if (modelFrom) use.minMissing = *modelFrom;
        if (modelUpTo) use.maxGap = *modelUpTo;
        fillers.push_back(std::make_unique<ModelFiller>(model, bestDevice(), use));
#else
        throw std::invalid_argument("this build has no model support; configure with -DDATAFILL_BUILD_MODEL=ON");
#endif
    }

    std::unique_ptr<SequenceSource> source;
    if (data.empty()) source = std::make_unique<SyntheticSource>(synthetic);
    else source = std::make_unique<MemorySource>(loadSplit(data, split));
    if (!gapsFrom.empty()) {
        const Sequence first = source->load(0);
        mask.patterns = std::make_shared<const std::vector<GapPattern>>(loadGapPatterns(gapsFrom, first.markerNames, first.frameRate()));
    }
    std::vector<Report> reports;
    for (const auto& filler : fillers) {
        if (!method.empty() && filler->name() != method) continue;
        reports.push_back(evaluate(*source, *filler, mask, synthetic.seed));
    }
    if (reports.empty()) throw std::invalid_argument("unknown method " + method);
    std::fputs((method.empty() ? formatComparison(reports) : formatReport(reports.front())).c_str(), stdout);
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
