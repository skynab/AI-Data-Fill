// Fills the gaps in one recording.

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/baselines.hpp"
#include "datafill/csv.hpp"
#include "options.hpp"
#ifdef DATAFILL_WITH_MODEL
#include "datafill/model.hpp"
#endif

namespace {

constexpr const char* kUsage =
    "Usage: datafill_fill --in FILE --out FILE [options]\n"
    "Measured points are written back unchanged.\n"
    "  --in FILE       recording to fill\n"
    "  --out FILE      where to write the result; must not exist yet\n"
    "  --method NAME   hold, linear, cubic, rigid, pca, weighted, combined, neighbour\n"
    "                  or blended (default blended)\n"
    "  --model FILE    fill with a trained model instead (needs a build with DATAFILL_BUILD_MODEL)\n"
    "  --model-from N  use the model only in gaps with at least N markers missing on average,\n"
    "                  and its starting fill in the rest; 1 uses it for every gap (default 5\n"
    "                  for models that start from blended, otherwise 1)\n"
    "  --model-up-to N use the model only in gaps of up to N frames, and its starting fill in\n"
    "                  longer ones; 0 for any length (default the longest it was trained on\n"
    "                  for models that start from blended, otherwise 0)\n";

std::size_t countMissing(const datafill::Sequence& s) {
    return static_cast<std::size_t>(std::count(s.validity().begin(), s.validity().end(), std::uint8_t{0}));
}

int run(int argc, char** argv) {
    using namespace datafill;
    std::string in, out, method, modelPath;
    std::optional<double> modelFrom;
    std::optional<std::size_t> modelUpTo;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--in") in = value;
        else if (option == "--out") out = value;
        else if (option == "--method") method = value;
        else if (option == "--model") modelPath = value;
        else if (option == "--model-from") modelFrom = parseReal(option, value);
        else if (option == "--model-up-to") modelUpTo = parseInteger<std::size_t>(option, value);
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if ((modelFrom || modelUpTo) && modelPath.empty()) {
        throw std::invalid_argument("--model-from and --model-up-to need --model");
    }
    if (in.empty() || out.empty()) throw std::invalid_argument("--in and --out are required");
    if (!method.empty() && !modelPath.empty()) throw std::invalid_argument("use either --method or --model");
    if (std::filesystem::exists(out)) throw std::runtime_error(out + " already exists");

    std::unique_ptr<Filler> filler;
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
        filler = std::make_unique<ModelFiller>(model, bestDevice(), use);
#else
        throw std::invalid_argument("this build has no model support; configure with -DDATAFILL_BUILD_MODEL=ON");
#endif
    } else {
        if (method.empty()) method = "blended";
        for (auto& candidate : allBaselines()) {
            if (candidate->name() == method) filler = std::move(candidate);
        }
        if (!filler) throw std::invalid_argument("unknown method " + method);
    }

    const Sequence input = readCsv(in);
    const Sequence filled = filler->fill(input);
    writeCsv(filled, out);
    const std::size_t before = countMissing(input), after = countMissing(filled);
    std::printf("%s filled %zu of %zu missing points in %zu frames\n", filler->name().c_str(), before - after, before,
                input.frames());
    if (after > 0) std::printf("%zu points are still missing: their markers were never measured in this recording\n", after);
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
