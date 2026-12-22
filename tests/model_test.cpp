#include "datafill/model.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>

#include "datafill/baselines.hpp"
#include "datafill/evaluator.hpp"
#include "datafill/synthetic.hpp"

namespace datafill {
namespace {

Sequence cleanSequence(std::size_t index = 0) {
    SyntheticConfig config;
    config.frames = 300;
    return SyntheticSource(config).load(index);
}

GapModel smallModel(bool randomOutput, Base base = Base::combined) {
    torch::manual_seed(1);
    ModelConfig config;
    config.markers = 45;
    config.width = 32;
    config.blocks = 3;
    config.base = base;
    GapModel model(config);
    if (randomOutput) {
        torch::NoGradGuard noGrad;
        for (auto& p : model->named_parameters()) {
            if (p.key().rfind("output", 0) == 0) p.value().normal_(0, 0.1);
        }
    }
    return model;
}

TEST(ModelInput, IgnoresWhereTheRecordingTookPlace) {
    const Sequence masked = hidePoints(cleanSequence(), {}, 1);
    const ModelInput input = makeModelInput(masked, Base::combined);
    EXPECT_TRUE(input.features.isfinite().all().item<bool>());
    EXPECT_TRUE(input.base.isfinite().all().item<bool>());
    // Moving the whole recording must not change what the network sees, only the base.
    Sequence moved(masked.frames(), masked.markers(), masked.frameRate());
    for (std::size_t t = 0; t < masked.frames(); ++t) {
        for (std::size_t m = 0; m < masked.markers(); ++m) {
            if (masked.valid(t, m)) moved.setPoint(t, m, masked.point(t, m) + Vec3{1024, 0, -512});
        }
    }
    EXPECT_TRUE(torch::allclose(makeModelInput(moved, Base::combined).features, input.features, 0, 1e-3));
}

TEST(ModelInput, ScaleIsZeroExactlyWherePointsAreMeasured) {
    const Sequence masked = hidePoints(cleanSequence(), {}, 1);
    const torch::Tensor scale = makeModelInput(masked, Base::combined).scale;
    for (std::size_t t = 0; t < masked.frames(); ++t) {
        for (std::size_t m = 0; m < masked.markers(); ++m) {
            const float s = scale[static_cast<std::int64_t>(m)][static_cast<std::int64_t>(t)].item<float>();
            ASSERT_EQ(masked.valid(t, m), s == 0);
        }
    }
}

TEST(GapModel, UntrainedModelIsItsStartingFill) {
    const Sequence masked = hidePoints(cleanSequence(), {}, 1);
    const Sequence linear = ModelFiller(smallModel(false, Base::linear), torch::kCPU).fill(masked);
    EXPECT_EQ(linear.points(), LinearFiller().fill(masked).points());
    const Sequence combined = ModelFiller(smallModel(false, Base::combined), torch::kCPU).fill(masked);
    EXPECT_EQ(combined.points(), CombinedFiller().fill(masked).points());
}

TEST(GapModel, KeepsMeasuredPointsAndSkipsMarkersNeverMeasured) {
    const Sequence clean = cleanSequence();
    Sequence masked = hidePoints(clean, {}, 1);
    for (std::size_t t = 0; t < masked.frames(); ++t) masked.setMissing(t, 7);
    const Sequence filled = ModelFiller(smallModel(true), torch::kCPU).fill(masked);
    for (std::size_t t = 0; t < clean.frames(); ++t) {
        for (std::size_t m = 0; m < clean.markers(); ++m) {
            ASSERT_EQ(filled.valid(t, m), m != 7);
            if (masked.valid(t, m)) ASSERT_EQ(filled.point(t, m).x, clean.point(t, m).x);
        }
    }
}

TEST(GapModel, RejectsWrongMarkerCount) {
    EXPECT_THROW(ModelFiller(smallModel(false), torch::kCPU).fill(Sequence(10, 3, 100)), std::invalid_argument);
}

TEST(GapModel, SaveAndLoadGiveTheSameFill) {
    const GapModel model = smallModel(true);
    const std::string path = (std::filesystem::temp_directory_path() / "datafill_model_test.pt").string();
    saveModel(model, path);
    const GapModel loaded = loadModel(path);
    std::remove(path.c_str());
    EXPECT_EQ(loaded->config().width, 32);
    EXPECT_EQ(loaded->config().base, Base::combined);
    const Sequence masked = hidePoints(cleanSequence(), {}, 1);
    EXPECT_EQ(ModelFiller(model, torch::kCPU).fill(masked).points(),
              ModelFiller(loaded, torch::kCPU).fill(masked).points());
}

TEST(GapModel, RemembersItsMarkersAndFrameRate) {
    const Sequence clean = cleanSequence();
    ModelConfig config = smallModel(false)->config();
    config.markerNames = clean.markerNames;
    config.frameRate = clean.frameRate();
    const std::string path = (std::filesystem::temp_directory_path() / "datafill_names_test.pt").string();
    saveModel(GapModel(config), path);
    const GapModel loaded = loadModel(path);
    std::remove(path.c_str());
    EXPECT_EQ(loaded->config().markerNames, clean.markerNames);

    const ModelFiller filler(loaded, torch::kCPU);
    EXPECT_NO_THROW(filler.fill(clean));
    Sequence swapped = clean;
    std::swap(swapped.markerNames[0], swapped.markerNames[1]);
    EXPECT_THROW(filler.fill(swapped), std::invalid_argument);
    EXPECT_THROW(filler.fill(Sequence(10, 45, 100)), std::invalid_argument);
}

TEST(GapModel, ExplainsBadFiles) {
    const std::string path = (std::filesystem::temp_directory_path() / "datafill_bad_model_test.pt").string();
    const auto messageFor = [](const std::string& file) -> std::string {
        try {
            loadModel(file);
        } catch (const std::runtime_error& error) {
            return error.what();
        }
        return "loaded";
    };
    EXPECT_EQ(messageFor(path), "no such model file: " + path);
    std::ofstream(path) << "not a model";
    EXPECT_EQ(messageFor(path), path + " is not a model saved by datafill_train");
    std::remove(path.c_str());
}

TEST(GapModel, LoadsFilesFromBeforeTheStartingFillWasSaved) {
    const GapModel model = smallModel(true, Base::linear);
    const std::string path = (std::filesystem::temp_directory_path() / "datafill_old_model_test.pt").string();
    torch::serialize::OutputArchive archive, weights;
    archive.write("config", torch::tensor({45, 32, 3}, torch::kInt64));
    model->save(weights);
    archive.write("weights", weights);
    archive.save_to(path);
    const GapModel loaded = loadModel(path);
    std::remove(path.c_str());
    EXPECT_EQ(loaded->config().base, Base::linear);
}

TEST(Batch, IsReproducibleAndMarksOnlyHiddenPoints) {
    const std::vector<Sequence> sequences{cleanSequence(0), cleanSequence(1)};
    const Batch a = makeBatch(sequences, 4, 100, {}, Base::combined, 5), b = makeBatch(sequences, 4, 100, {}, Base::combined, 5);
    EXPECT_TRUE(torch::equal(a.features, b.features));
    EXPECT_TRUE(torch::equal(a.target, b.target));
    EXPECT_FALSE(torch::equal(a.features, makeBatch(sequences, 4, 100, {}, Base::combined, 6).features));
    EXPECT_EQ(a.features.size(0), 4);
    EXPECT_EQ(a.features.size(2), 100);
    EXPECT_TRUE(torch::equal(a.hidden, (a.scale > 0).to(torch::kFloat32)));
    EXPECT_GT(a.hidden.sum().item<float>(), 0);
    EXPECT_FALSE(torch::equal(a.features[0], a.features[1]));
}

TEST(GapLoss, MatchesHandCalculation) {
    // One marker, five frames, frames 1 and 2 hidden, a constant 3-4-0 error: 5 mm each.
    Batch batch;
    batch.hidden = torch::tensor({0.f, 1.f, 1.f, 0.f, 0.f}).reshape({1, 1, 5});
    batch.known = torch::ones({1, 1, 5});
    batch.target = torch::zeros({1, 3, 5});
    const torch::Tensor correction = torch::tensor({3.f, 4.f, 0.f}).reshape({1, 3, 1}) * batch.hidden;
    EXPECT_NEAR(gapLoss(correction, batch, 0).item<float>(), 5, 1e-3);
    // Steps 0-1, 1-2 and 2-3 touch the gap, with errors 5, 0 (0.01 after smoothing) and 5.
    EXPECT_NEAR(gapLoss(correction, batch, 3).item<float>(), 5 + 3 * 10.01 / 3, 1e-3);
}

TEST(GapLoss, OfNoCorrectionIsTheErrorOfTheStartingFill) {
    const Batch batch = makeBatch({cleanSequence()}, 2, 200, {}, Base::combined, 1);
    const double loss = gapLoss(torch::zeros_like(batch.target), batch, 0).item<double>();
    const torch::Tensor error = batch.target.reshape({2, 45, 3, 200}).square().sum(2).sqrt();
    EXPECT_NEAR(loss, (error.sum() / batch.hidden.sum()).item<double>(), 0.01);
}

TEST(Training, ReducesTheLoss) {
    const std::vector<Sequence> sequences{cleanSequence()};
    GapModel model = smallModel(false);
    torch::optim::AdamW optimizer(model->parameters(), torch::optim::AdamWOptions(3e-3));
    const Batch batch = makeBatch(sequences, 4, 96, {}, Base::combined, 1);
    const double before = gapLoss(model->forward(batch.features, batch.scale), batch, 1).item<double>();
    for (int i = 0; i < 60; ++i) {
        optimizer.zero_grad();
        gapLoss(model->forward(batch.features, batch.scale), batch, 1).backward();
        optimizer.step();
    }
    EXPECT_LT(gapLoss(model->forward(batch.features, batch.scale), batch, 1).item<double>(), before * 0.5);
}

}  // namespace
}  // namespace datafill
