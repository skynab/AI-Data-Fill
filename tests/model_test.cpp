#include "datafill/model.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>

#include "../src/attention.hpp"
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
    const Sequence blended = ModelFiller(smallModel(false, Base::blended), torch::kCPU).fill(masked);
    EXPECT_EQ(blended.points(), BlendedFiller().fill(masked).points());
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

TEST(GapModel, LeavesGapsWithFewMarkersMissingToTheStartingFill) {
    Sequence masked = cleanSequence();
    const auto hide = [&](std::size_t marker, std::size_t begin, std::size_t end) {
        for (std::size_t t = begin; t < end; ++t) masked.setMissing(t, marker);
    };
    hide(0, 0, masked.frames());  // Never measured, so not counted.
    hide(1, 20, 40);              // Alone.
    hide(2, 100, 120);            // 3 missing for the first half and 2 for the second: 2.5 on average.
    hide(3, 100, 110);            // 3 missing throughout.
    hide(4, 90, 120);             // 1, then 3, then 2: 2 on average.
    const GapModel model = smallModel(true);
    const Sequence start = CombinedFiller().fill(masked), all = ModelFiller(model, torch::kCPU).fill(masked);
    const Sequence some = ModelFiller(model, torch::kCPU, {.minMissing = 2.5}).fill(masked);
    for (std::size_t m = 1; m < 5; ++m) {
        for (const Gap& gap : findGaps(masked, m)) {
            for (std::size_t t = gap.begin; t < gap.end; ++t) {
                ASSERT_NE(all.point(t, m).x, start.point(t, m).x);
                ASSERT_EQ(some.point(t, m).x, (m == 2 || m == 3 ? all : start).point(t, m).x) << "marker " << m;
            }
        }
    }
    EXPECT_FALSE(some.valid(0, 0));
}

TEST(GapModel, LeavesLongGapsToTheStartingFill) {
    Sequence masked = cleanSequence();
    for (std::size_t t = 100; t < 121; ++t) masked.setMissing(t, 1);  // 21 frames.
    for (std::size_t t = 200; t < 220; ++t) masked.setMissing(t, 1);  // 20 frames.
    const GapModel model = smallModel(true);
    const Sequence start = CombinedFiller().fill(masked), all = ModelFiller(model, torch::kCPU).fill(masked);
    const Sequence some = ModelFiller(model, torch::kCPU, {.maxGap = 20}).fill(masked);
    for (std::size_t t = 100; t < 121; ++t) ASSERT_EQ(some.point(t, 1).x, start.point(t, 1).x);
    for (std::size_t t = 200; t < 220; ++t) {
        ASSERT_NE(all.point(t, 1).x, start.point(t, 1).x);
        ASSERT_EQ(some.point(t, 1).x, all.point(t, 1).x);
    }
}

TEST(GapModel, DefaultUseDependsOnTheStartingFill) {
    ModelConfig config;
    config.longestGap = 60;
    config.base = Base::combined;
    EXPECT_EQ(defaultUse(config).minMissing, 1);
    EXPECT_EQ(defaultUse(config).maxGap, 0u);
    config.base = Base::blended;
    EXPECT_EQ(defaultUse(config).minMissing, 5);
    EXPECT_EQ(defaultUse(config).maxGap, 60u);
}

GapModel smallAttention(std::int64_t window) {
    torch::manual_seed(1);
    ModelConfig config;
    config.markers = 45;
    config.width = 32;
    config.blocks = 2;
    config.architecture = Architecture::attention;
    config.window = window;
    GapModel model(config);
    torch::NoGradGuard noGrad;
    for (auto& p : model->named_parameters()) {
        if (p.key().rfind("attention.output.", 0) == 0) p.value().normal_(0, 0.1);
    }
    return model;
}

TEST(Attention, UntrainedModelIsItsStartingFill) {
    ModelConfig config = smallAttention(100)->config();
    const Sequence masked = hidePoints(cleanSequence(), {}, 1);
    EXPECT_EQ(ModelFiller(GapModel(config), torch::kCPU).fill(masked).points(), CombinedFiller().fill(masked).points());
}

TEST(Attention, SurvivesWholeFramesAndMarkersMissing) {
    Sequence masked = hidePoints(cleanSequence(), {}, 1);
    for (std::size_t t = 0; t < masked.frames(); ++t) masked.setMissing(t, 7);
    for (std::size_t m = 0; m < masked.markers(); ++m) {
        for (std::size_t t = 50; t < 80; ++t) masked.setMissing(t, m);
    }
    const Sequence filled = ModelFiller(smallAttention(100), torch::kCPU).fill(masked);
    for (std::size_t t = 0; t < masked.frames(); ++t) {
        for (std::size_t m = 0; m < masked.markers(); ++m) ASSERT_EQ(filled.valid(t, m), m != 7);
    }
}

TEST(Attention, OrderMattersAcrossTimeOnly) {
    torch::manual_seed(1);
    torch::NoGradGuard noGrad;
    const torch::Tensor tokens = torch::randn({1, 10, 64}), order = torch::randperm(10);
    for (const bool rotary : {false, true}) {
        SelfAttention layer(64, 2, rotary);
        const torch::Tensor shuffledAfter = layer->forward(tokens).index_select(1, order);
        const torch::Tensor shuffledBefore = layer->forward(tokens.index_select(1, order));
        EXPECT_EQ(torch::allclose(shuffledBefore, shuffledAfter, 1e-3, 1e-5), !rotary);
    }
}

TEST(Attention, WindowsCoverEveryFrameAndAgreeWithOnePassWhenTheyCan) {
    GapModel windowed = smallAttention(100), whole = smallAttention(0);
    const ModelInput input = makeModelInput(hidePoints(cleanSequence(), {}, 1), Base::combined);
    const auto crop = [&](std::int64_t start, std::int64_t frames) {
        ModelInput part;
        part.features = input.features.narrow(1, start, frames);
        part.scale = input.scale.narrow(1, start, frames);
        return part;
    };
    const torch::Tensor all = correctionFor(windowed, input, torch::kCPU);
    // The first frame is seen by the first window only, and the last by the last only.
    EXPECT_TRUE(torch::allclose(all.narrow(1, 0, 1), correctionFor(whole, crop(0, 100), torch::kCPU).narrow(1, 0, 1), 1e-4, 1e-3));
    EXPECT_TRUE(torch::allclose(all.narrow(1, 299, 1), correctionFor(whole, crop(200, 100), torch::kCPU).narrow(1, 99, 1), 1e-4, 1e-3));
    EXPECT_TRUE(torch::allclose(correctionFor(windowed, crop(0, 100), torch::kCPU), correctionFor(whole, crop(0, 100), torch::kCPU)));
}

TEST(Attention, AcceptsAnyLength) {
    GapModel model = smallAttention(0);
    const ModelInput input = makeModelInput(hidePoints(cleanSequence(), {}, 1), Base::combined);
    for (const std::int64_t frames : {1, 3, 4, 97}) {
        ModelInput part;
        part.features = input.features.narrow(1, 0, frames);
        part.scale = input.scale.narrow(1, 0, frames);
        const torch::Tensor out = correctionFor(model, part, torch::kCPU);
        EXPECT_EQ(out.size(1), frames);
        EXPECT_TRUE(out.isfinite().all().item<bool>());
    }
}

TEST(Attention, GpuAgreesWithCpu) {
    if (bestDevice() == torch::kCPU) GTEST_SKIP() << "no GPU";
    GapModel model = smallAttention(100);
    const ModelInput input = makeModelInput(hidePoints(cleanSequence(), {}, 1), Base::combined);
    const torch::Tensor cpu = correctionFor(model, input, torch::kCPU);
    model->to(bestDevice());
    EXPECT_TRUE(torch::allclose(correctionFor(model, input, bestDevice()), cpu, 1e-2, 1e-2));
}

TEST(Attention, SaveAndLoadKeepTheArchitecture) {
    const GapModel model = smallAttention(100);
    const std::string path = (std::filesystem::temp_directory_path() / "datafill_attention_test.pt").string();
    saveModel(model, path);
    const GapModel loaded = loadModel(path);
    std::remove(path.c_str());
    EXPECT_EQ(loaded->config().window, 100);
    const Sequence masked = hidePoints(cleanSequence(), {}, 1);
    EXPECT_EQ(ModelFiller(model, torch::kCPU).fill(masked).points(), ModelFiller(loaded, torch::kCPU).fill(masked).points());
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

TEST(GapModel, RemembersWhatItWasTrainedOn) {
    const Sequence clean = cleanSequence();
    ModelConfig config = smallModel(false)->config();
    config.markerNames = clean.markerNames;
    config.frameRate = clean.frameRate();
    config.longestGap = 60;
    const std::string path = (std::filesystem::temp_directory_path() / "datafill_names_test.pt").string();
    saveModel(GapModel(config), path);
    const GapModel loaded = loadModel(path);
    std::remove(path.c_str());
    EXPECT_EQ(loaded->config().markerNames, clean.markerNames);
    EXPECT_EQ(loaded->config().longestGap, 60);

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
    EXPECT_EQ(loaded->config().longestGap, 0);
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

TEST(Batch, LongSequencesGiveMoreWindows) {
    // One window fits the short sequence and 201 the long one. Marker 0 tells them apart.
    SyntheticConfig config;
    config.frames = 296;
    const Sequence longOne = SyntheticSource(config).load(0);
    config.frames = 96;
    Sequence shortOne = SyntheticSource(config).load(0);
    for (std::size_t t = 0; t < 96; ++t) shortOne.setMissing(t, 0);
    const Batch batch = makeBatch({shortOne, longOne}, 40, 96, {}, Base::linear, 1);
    const auto fromLong = (batch.known.index({torch::indexing::Slice(), 0}).sum(1) > 0).sum().item<std::int64_t>();
    EXPECT_GE(fromLong, 37);
}

TEST(GapLoss, OfNoCorrectionIsTheErrorOfTheStartingFill) {
    const Batch batch = makeBatch({cleanSequence()}, 2, 200, {}, Base::combined, 1);
    const double loss = gapLoss(torch::zeros_like(batch.target), batch, 0).item<double>();
    const torch::Tensor error = batch.target.reshape({2, 45, 3, 200}).square().sum(2).sqrt();
    EXPECT_NEAR(loss, (error.sum() / batch.hidden.sum()).item<double>(), 0.01);
}

/// Loss on one fixed batch after training on it, as a share of the loss before.
double memorise(GapModel model, int steps) {
    torch::optim::AdamW optimizer(model->parameters(), torch::optim::AdamWOptions(3e-3));
    const Batch batch = makeBatch({cleanSequence()}, 4, 96, {}, Base::combined, 1);
    const auto loss = [&] { return gapLoss(model->forward(batch.features, batch.scale), batch, 1); };
    const double before = loss().item<double>();
    for (int i = 0; i < steps; ++i) {
        optimizer.zero_grad();
        loss().backward();
        torch::nn::utils::clip_grad_norm_(model->parameters(), 1.0);
        optimizer.step();
    }
    return loss().item<double>() / before;
}

TEST(Training, ConvolutionLearns) { EXPECT_LT(memorise(smallModel(false), 60), 0.5); }

TEST(Training, AttentionLearns) {
    const ModelConfig config = smallAttention(0)->config();
    torch::manual_seed(1);
    const double left = memorise(GapModel(config), 200);
    EXPECT_LT(left, 0.5) << left;
}

}  // namespace
}  // namespace datafill
