#include "datafill/c3d.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/csv.hpp"
#include "temp_folder.hpp"

namespace datafill {
namespace {

struct Point {
    float x, y, z, residual;
};

/// Builds C3D files from the format description, independently of the reader.
struct Builder {
    int processor = 84;
    bool reals = true;
    float scale = 0.1f;  ///< For whole numbers.
    std::vector<std::string> labels = {"A", "B"};
    std::vector<std::vector<Point>> frames = {{{10, 20, 30, 1}, {40, 50, 60, 2}}, {{11, 21, 31, 1}, {41, 51, 61, 2}}};
    std::string units = "mm", up = "+Y";
    float rate = 120;
    int analog = 0;
    int firstFrame = 1;
    int lastFrame = -1;  ///< -1 for the true one.
    std::string extra;   ///< More parameter records.

    std::string word(int value) const {
        const char low = static_cast<char>(value & 255), high = static_cast<char>(value >> 8 & 255);
        return processor == 86 ? std::string{high, low} : std::string{low, high};
    }
    std::string real(float value) const {
        const auto bits = std::bit_cast<std::uint32_t>(processor == 85 ? value * 4 : value);
        const int high = static_cast<int>(bits >> 16), low = static_cast<int>(bits & 0xffff);
        return processor == 84 ? word(low) + word(high) : word(high) + word(low);
    }
    std::string record(int id, const std::string& name, const std::string& body) const {
        // The link counts from its own position to the next record.
        return std::string{static_cast<char>(name.size()), static_cast<char>(id)} + name +
               word(static_cast<int>(body.size()) + 2) + body;
    }
    std::string group(int id, const std::string& name) const { return record(-id, name, std::string(1, '\0')); }
    std::string parameter(int id, const std::string& name, int type, const std::vector<int>& dimensions, const std::string& data) const {
        std::string body{static_cast<char>(type), static_cast<char>(dimensions.size())};
        for (const int d : dimensions) body += static_cast<char>(d);
        return record(id, name, body + data + '\0');
    }
    std::string textList(int id, const std::string& name, const std::vector<std::string>& values) const {
        std::string data;
        for (std::string value : values) {
            value.resize(16, ' ');
            data += value;
        }
        return parameter(id, name, -1, {16, static_cast<int>(values.size())}, data);
    }
    std::string build() const {
        std::string parameters{1, 0x50, 0, static_cast<char>(processor)};
        parameters += textList(1, "LABELS", labels);  // Before its group, which is allowed.
        parameters += group(1, "POINT") + group(2, "TRIAL");
        if (!units.empty()) parameters += parameter(1, "UNITS", -1, {static_cast<int>(units.size())}, units);
        if (!up.empty()) parameters += parameter(1, "Y_SCREEN", -1, {static_cast<int>(up.size())}, up);
        parameters += parameter(1, "RATE", 4, {}, real(rate)) + extra + std::string(2, '\0');
        parameters.resize((parameters.size() + 511) / 512 * 512);
        parameters[2] = static_cast<char>(parameters.size() / 512);

        const int last = lastFrame >= 0 ? lastFrame : firstFrame + static_cast<int>(frames.size()) - 1;
        std::string header{2, 0x50};
        header += word(static_cast<int>(frames.at(0).size())) + word(analog) + word(firstFrame) + word(last) + word(0) +
                  real(reals ? -1.0f : scale) + word(static_cast<int>(parameters.size() / 512) + 2) + word(analog) + real(rate);
        header.resize(512);

        std::string data;
        const auto number = [&](float v) { return reals ? real(v) : word(static_cast<int>(std::lround(v))); };
        for (const auto& frame : frames) {
            for (const Point& p : frame) {
                const float s = reals ? 1 : scale;
                data += number(p.x / s) + number(p.y / s) + number(p.z / s) + number(p.residual);
            }
            for (int i = 0; i < analog; ++i) data += number(7);
        }
        data.resize((data.size() + 511) / 512 * 512);
        return header + parameters + data;
    }
};

C3dRecording read(const std::string& bytes, const std::string& up = "") {
    const TempFolder folder;
    return readC3d(folder.write("a.c3d", bytes), {up});
}

std::string errorFrom(const std::string& bytes) {
    try {
        read(bytes);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "no error";
}

void expectPoint(const Sequence& s, std::size_t t, std::size_t m, Vec3 p) {
    ASSERT_TRUE(s.valid(t, m)) << t << ' ' << m;
    EXPECT_NEAR(s.point(t, m).x, p.x, 1e-3);
    EXPECT_NEAR(s.point(t, m).y, p.y, 1e-3);
    EXPECT_NEAR(s.point(t, m).z, p.z, 1e-3);
}

TEST(C3d, ReadsEveryNumberFormat) {
    for (const int processor : {84, 85, 86}) {
        for (const bool reals : {true, false}) {
            SCOPED_TRACE(std::to_string(processor) + (reals ? " real" : " whole"));
            Builder file;
            file.processor = processor;
            file.reals = reals;
            file.analog = 3;
            file.frames[1][0].x = -11.5f;
            file.frames[1][1].residual = -1;
            const C3dRecording r = read(file.build());
            const Sequence& s = r.sequence;
            ASSERT_EQ(s.frames(), 2u);
            ASSERT_EQ(s.markers(), 2u);
            EXPECT_EQ(s.frameRate(), 120);
            EXPECT_EQ(s.markerNames, (std::vector<std::string>{"A", "B"}));
            expectPoint(s, 0, 0, {10, 20, 30});
            expectPoint(s, 0, 1, {40, 50, 60});
            expectPoint(s, 1, 0, {-11.5f, 21, 31});
            EXPECT_FALSE(s.valid(1, 1));
            EXPECT_TRUE(r.notes.empty());
            EXPECT_TRUE(s.alreadyFilled.empty());
        }
    }
}

TEST(C3d, MissingPoints) {
    Builder file;
    file.frames = {{{0, 0, 0, 0}, {NAN, 1, 1, 1}}, {{0, 0, 1, 1}, {1, 1, 1, NAN}}};
    const Sequence s = read(file.build()).sequence;
    EXPECT_FALSE(s.valid(0, 0));
    EXPECT_FALSE(s.valid(0, 1));
    EXPECT_TRUE(s.valid(1, 0));
    EXPECT_FALSE(s.valid(1, 1));
}

TEST(C3d, FindsPointsMarkedAsFilled) {
    Builder file;
    file.frames[0][0].residual = 0;
    file.frames[0][1].residual = 0x0300;  // Seen by two cameras, residual 0.
    file.frames[1][0].residual = 0.5f;    // A fraction is not zero.
    const Sequence marked = read(file.build()).sequence;
    EXPECT_EQ(countAlreadyFilled(marked), 2u);
    ASSERT_EQ(marked.alreadyFilled.size(), 2u);
    EXPECT_EQ(marked.alreadyFilled[1].marker, 1u);
    EXPECT_EQ(marked.alreadyFilled[1].begin, 0u);
    EXPECT_EQ(marked.alreadyFilled[1].end, 1u);
    // A marker that is 0 throughout was computed, which says nothing about gaps.
    file.frames[1][1].residual = 0;
    const C3dRecording computed = read(file.build());
    EXPECT_EQ(countAlreadyFilled(computed.sequence), 1u);
    EXPECT_EQ(computed.notes.size(), 1u);
    // If every residual is 0, the program simply did not record them.
    for (auto& frame : file.frames) {
        for (Point& p : frame) p.residual = 0;
    }
    EXPECT_EQ(countAlreadyFilled(read(file.build()).sequence), 0u);
    EXPECT_TRUE(read(file.build()).notes.empty());
}

TEST(C3d, LeavesOutSubjectsNeverMeasured) {
    Builder file;
    file.labels = {"Body1:A", "Body2:A", "Body2:B"};
    file.frames = {{{0, 0, 0, -1}, {1, 2, 3, 1}, {4, 5, 6, 1}}, {{0, 0, 0, -1}, {1, 2, 3, 0}, {4, 5, 7, 1}}};
    const C3dRecording r = read(file.build());
    EXPECT_EQ(r.sequence.markerNames, (std::vector<std::string>{"A", "B"}));
    expectPoint(r.sequence, 1, 1, {4, 5, 7});
    ASSERT_EQ(r.sequence.alreadyFilled.size(), 1u);
    EXPECT_EQ(r.sequence.alreadyFilled[0].marker, 0u);
    EXPECT_EQ(r.notes.size(), 1u);
    // Two people: keep both, apart.
    file.frames[0][0] = {7, 8, 9, 1};
    EXPECT_EQ(read(file.build()).sequence.markerNames, file.labels);
}

TEST(C3d, EmptyMarkersDoNotMakeTheOthersLookComputed) {
    Builder file;
    file.frames = {{{1, 2, 3, 0}, {0, 0, 0, -1}}, {{1, 2, 4, 0}, {0, 0, 0, -1}}};
    EXPECT_TRUE(read(file.build()).notes.empty());
}

TEST(C3d, JoinsFilledFramesIntoRuns) {
    Builder file;
    file.frames.clear();
    // Marker A: residual 0 in frames 1-2 and 4-5, with 3 missing between them.
    for (const float residual : {1, 0, 0, -1, 0, 0, 1, 0}) file.frames.push_back({{1, 2, 3, residual}, {4, 5, 6, 1}});
    const Sequence s = read(file.build()).sequence;
    ASSERT_EQ(s.alreadyFilled.size(), 3u);
    const std::size_t expected[][2] = {{1, 3}, {4, 6}, {7, 8}};
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(s.alreadyFilled[i].marker, 0u);
        EXPECT_EQ(s.alreadyFilled[i].begin, expected[i][0]);
        EXPECT_EQ(s.alreadyFilled[i].end, expected[i][1]);
    }
}

TEST(C3d, ConvertsUnits) {
    Builder file;
    file.units = "m";
    expectPoint(read(file.build()).sequence, 0, 0, {10000, 20000, 30000});
    file.units = "cm";
    expectPoint(read(file.build()).sequence, 0, 0, {100, 200, 300});
    file.units = "";
    const C3dRecording assumed = read(file.build());
    expectPoint(assumed.sequence, 0, 0, {10, 20, 30});
    EXPECT_EQ(assumed.notes.size(), 1u);
    file.units = "furlong";
    EXPECT_NE(errorFrom(file.build()).find("unknown units 'furlong'"), std::string::npos);
}

TEST(C3d, TurnsEveryAxisUprightWithoutMirroring) {
    const std::vector<std::pair<std::string, Vec3>> ups = {{"+X", {1, 0, 0}}, {"-X", {-1, 0, 0}}, {"+Y", {0, 1, 0}},
                                                           {"-Y", {0, -1, 0}}, {"+Z", {0, 0, 1}}, {"-Z", {0, 0, -1}}};
    for (const auto& [name, axis] : ups) {
        SCOPED_TRACE(name);
        Builder file;
        file.up = name;
        file.labels = {"X", "Y", "Z", "Up"};
        file.frames = {{{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {axis.x, axis.y, axis.z, 1}}};
        const Sequence s = read(file.build()).sequence;
        expectPoint(s, 0, 3, {0, 1, 0});
        const Vec3 x = s.point(0, 0), y = s.point(0, 1), z = s.point(0, 2);
        const float determinant = x.x * (y.y * z.z - y.z * z.y) - x.y * (y.x * z.z - y.z * z.x) + x.z * (y.x * z.y - y.y * z.x);
        EXPECT_NEAR(determinant, 1, 1e-6);
    }
}

TEST(C3d, NeverGuessesWhichAxisIsUp) {
    Builder file;
    file.up = "";
    EXPECT_NE(errorFrom(file.build()).find("which axis is up"), std::string::npos);
    expectPoint(read(file.build(), "z").sequence, 0, 0, {10, 30, -20});
    file.up = "+Y";  // The option wins over the file.
    const C3dRecording overruled = read(file.build(), "z");
    expectPoint(overruled.sequence, 0, 0, {10, 30, -20});
    EXPECT_EQ(overruled.notes.size(), 1u);
    EXPECT_THROW(read(file.build(), "north"), std::invalid_argument);
}

TEST(C3d, TidiesMarkerNames) {
    const auto names = [](std::vector<std::string> labels) {
        Builder file;
        file.labels = std::move(labels);
        file.frames = {std::vector<Point>(4, {1, 2, 3, 1})};
        const Sequence s = read(file.build()).sequence;
        const TempFolder folder;
        writeCsv(s, folder.path / "a.csv");  // Must accept the names.
        return s.markerNames;
    };
    using Names = std::vector<std::string>;
    EXPECT_EQ(names({"Al:A", "Al:B", "*3", "C"}), (Names{"A", "B", "*3", "C"}));
    EXPECT_EQ(names({"Al:A", "Bo:A", "Al:B", "Bo:B"}), (Names{"Al:A", "Bo:A", "Al:B", "Bo:B"}));
    EXPECT_EQ(names({"Al:A", "A", "B", "C"}), (Names{"Al:A", "A", "B", "C"}));  // Removing it would make two As.
    EXPECT_EQ(names({"A", "A", "A_2", ""}), (Names{"A", "A_3", "A_2", "unnamed4"}));
    EXPECT_EQ(names({"A,B", "A_B", "C"}), (Names{"A_B_2", "A_B", "C", "unnamed4"}));
}

TEST(C3d, LeavesOutComputedResults) {
    Builder file;
    file.labels = {"A", "KneeAngle"};
    file.extra = file.textList(1, "ANGLES", {"KneeAngle", ""});
    const C3dRecording r = read(file.build());
    EXPECT_EQ(r.sequence.markerNames, std::vector<std::string>{"A"});
    expectPoint(r.sequence, 1, 0, {11, 21, 31});
    EXPECT_EQ(r.notes.size(), 1u);
}

TEST(C3d, KeepsTheLastParameterIfItsLinkIsWrong) {
    Builder file;
    file.labels = {"A", "KneeAngle"};
    file.extra = file.textList(1, "ANGLES", {"KneeAngle"});
    file.extra.replace(8, 2, file.word(16129));  // As in SGI files published on c3d.org.
    const C3dRecording r = read(file.build());
    EXPECT_EQ(r.sequence.markerNames, std::vector<std::string>{"A"});
    EXPECT_EQ(r.notes.size(), 2u);
}

TEST(C3d, ReadsMoreThan255Markers) {
    Builder file;
    std::vector<std::string> all;
    for (int i = 0; i < 300; ++i) all.push_back("M" + std::to_string(i));
    file.labels.assign(all.begin(), all.begin() + 255);
    file.extra = file.textList(1, "LABELS2", {all.begin() + 255, all.end()});
    file.frames = {std::vector<Point>(300, {1, 2, 3, 1})};
    file.frames[0][299].x = 9;
    const Sequence s = read(file.build()).sequence;
    EXPECT_EQ(s.markerNames, all);
    expectPoint(s, 0, 299, {9, 2, 3});
}

TEST(C3d, ReadsMoreThan65535Frames) {
    Builder file;
    file.frames.assign(70000, {{1, 2, 3, 1}, {4, 5, 6, 1}});
    file.frames.back()[0].x = 9;
    file.lastFrame = 65535;
    EXPECT_NE(errorFrom(file.build()).find("more frames than it says"), std::string::npos);
    file.extra = file.parameter(1, "FRAMES", 2, {}, file.word(65535)) + file.parameter(1, "LONG_FRAMES", 4, {}, file.real(70000));
    EXPECT_EQ(read(file.build()).sequence.frames(), 70000u);
    file.extra = file.parameter(2, "ACTUAL_START_FIELD", 2, {2}, file.word(1) + file.word(0)) +
                 file.parameter(2, "ACTUAL_END_FIELD", 2, {2}, file.word(70000 & 0xffff) + file.word(70000 >> 16));
    const Sequence s = read(file.build()).sequence;
    ASSERT_EQ(s.frames(), 70000u);
    expectPoint(s, 69999, 0, {9, 2, 3});
}

TEST(C3d, ReadsPartOfATrial) {
    Builder file;
    file.firstFrame = 500;
    EXPECT_EQ(read(file.build()).sequence.frames(), 2u);
}

TEST(C3d, RejectsFilesCutShort) {
    Builder file;
    const std::vector<Point> frame = file.frames[0];
    file.frames.assign(1000, frame);
    const std::string whole = file.build();
    EXPECT_EQ(read(whole).sequence.frames(), 1000u);
    EXPECT_EQ(read(whole + std::string(2048, '\0')).sequence.frames(), 1000u);  // Padding is harmless.
    EXPECT_NE(errorFrom(whole.substr(0, whole.size() / 2)).find("cut short"), std::string::npos);
    EXPECT_NE(errorFrom("").find("not a C3D file"), std::string::npos);
    EXPECT_NE(errorFrom(std::string(2000, 'x')).find("not a C3D file"), std::string::npos);
}

/// Run with DATAFILL_SANITIZE to check that nothing reads out of bounds.
TEST(C3d, DamagedFilesNeverCrash) {
    const std::string good = Builder().build();
    const auto attempt = [](const std::string& bytes) {
        try {
            read(bytes);
        } catch (const std::runtime_error&) {
        }
    };
    for (std::size_t size = 0; size < good.size(); size += 7) attempt(good.substr(0, size));
    for (std::size_t at = 0; at < 800; ++at) {  // The header and the parameters.
        for (const int value : {0, 1, 127, 128, 255}) {
            std::string bad = good;
            bad[at] = static_cast<char>(value);
            attempt(bad);
        }
    }
}

}  // namespace
}  // namespace datafill
