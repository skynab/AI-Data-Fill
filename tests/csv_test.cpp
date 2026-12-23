#include "datafill/csv.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <stdexcept>

#include "datafill/masker.hpp"
#include "datafill/synthetic.hpp"
#include "temp_folder.hpp"

namespace datafill {
namespace {

std::string errorFrom(const std::string& text) {
    const TempFolder folder;
    try {
        readCsv(folder.write("a.csv", text));
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        return message.substr(message.find("a.csv"));
    }
    return "no error";
}

TEST(Csv, RoundTripIsExact) {
    const TempFolder folder;
    SyntheticConfig config;
    config.frames = 200;
    config.frameRate = 59.94f;
    const Sequence original = hidePoints(SyntheticSource(config).load(0), {}, 1);
    writeCsv(original, folder.path / "a.csv");
    const Sequence read = readCsv(folder.path / "a.csv");
    EXPECT_EQ(read.frameRate(), original.frameRate());
    EXPECT_EQ(read.markerNames, original.markerNames);
    EXPECT_EQ(read.segments, original.segments);
    EXPECT_EQ(read.validity(), original.validity());
    ASSERT_EQ(read.points().size(), original.points().size());
    for (std::size_t t = 0; t < original.frames(); ++t) {
        for (std::size_t m = 0; m < original.markers(); ++m) {
            if (!original.valid(t, m)) continue;
            const Vec3 a = original.point(t, m), b = read.point(t, m);
            ASSERT_EQ(std::memcmp(&a, &b, sizeof a), 0);
        }
    }
}

TEST(Csv, ReadsTheDocumentedFormat) {
    const TempFolder folder;
    // Windows line endings, no final newline, empty and "nan" cells.
    const Sequence s = readCsv(folder.write(
        "a.csv", "# frame_rate,120\r\nframe,A b.x,A b.y,A b.z,B.x,B.y,B.z\r\n0,1.5,900,3,,,\r\n1,nan,NaN,nan,10,905,-2e1"));
    ASSERT_EQ(s.frames(), 2u);
    EXPECT_EQ(s.markerNames, (std::vector<std::string>{"A b", "B"}));
    EXPECT_EQ(s.point(0, 0).x, 1.5f);
    EXPECT_FALSE(s.valid(0, 1));
    EXPECT_FALSE(s.valid(1, 0));
    EXPECT_EQ(s.point(1, 1).z, -20.0f);
    EXPECT_TRUE(s.segments.empty());
}

TEST(Csv, KeepsWhichPointsWereAlreadyFilled) {
    const TempFolder folder;
    Sequence s(5, 2, 100);
    for (std::size_t t = 0; t < 5; ++t) {
        for (std::size_t m = 0; m < 2; ++m) s.setPoint(t, m, {1, 2, 3});
    }
    s.markerNames = {"A b", "C"};
    s.alreadyFilled = {{0, 1, 3}, {1, 4, 5}};
    writeCsv(s, folder.path / "a.csv");
    const Sequence read = readCsv(folder.path / "a.csv");
    EXPECT_EQ(read.validity(), s.validity());  // Marked, not removed.
    ASSERT_EQ(read.alreadyFilled.size(), 2u);
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(read.alreadyFilled[i].marker, s.alreadyFilled[i].marker);
        EXPECT_EQ(read.alreadyFilled[i].begin, s.alreadyFilled[i].begin);
        EXPECT_EQ(read.alreadyFilled[i].end, s.alreadyFilled[i].end);
    }
    s.alreadyFilled = {{0, 1, 6}};
    EXPECT_THROW(writeCsv(s, folder.path / "b.csv"), std::invalid_argument);
}

TEST(Csv, SaysWhatIsWrongAndWhere) {
    const std::string top = "# frame_rate,120\nframe,A.x,A.y,A.z\n";
    EXPECT_EQ(errorFrom(top + "0,1,2\n"), "a.csv:3: expected 4 cells but found 3");
    EXPECT_EQ(errorFrom(top + "0,1,2,3\n2,1,2,3\n"), "a.csv:4: expected frame 1");
    EXPECT_EQ(errorFrom(top + "0,1,two,3\n"), "a.csv:3: column 3 is not a usable number");
    EXPECT_EQ(errorFrom(top + "0,1,inf,3\n"), "a.csv:3: column 3 is not a usable number");
    EXPECT_EQ(errorFrom(top + "0,1,,3\n"), "a.csv:3: marker A has only some of its coordinates");
    EXPECT_EQ(errorFrom("frame,A.x,A.y,A.z\n"), "a.csv:1: '# frame_rate' must come before the column names");
    EXPECT_EQ(errorFrom("# frame_rate,0\n"), "a.csv:1: frame_rate must be one positive number");
    EXPECT_EQ(errorFrom("# frame_rate,1\nframe,A.x,A.z,A.y\n"), "a.csv:2: columns 2 to 4 must be NAME.x, NAME.y and NAME.z");
    EXPECT_EQ(errorFrom("# frame_rate,1\nframe,A.x,A.y,A.z,A.x,A.y,A.z\n"), "a.csv:2: marker A appears twice");
    const std::string rest = "\n# frame_rate,1\nframe,A.x,A.y,A.z\n0,1,2,3\n";
    EXPECT_EQ(errorFrom("# filled,A,0,0" + rest), "no error");
    EXPECT_EQ(errorFrom("# filled,B,0,0" + rest), "a.csv:1: there is no marker B");
    EXPECT_EQ(errorFrom("# filled,A,0,1" + rest), "a.csv:1: the recording ends before frame 1");
    EXPECT_EQ(errorFrom("# filled,A,1,0" + rest), "a.csv:1: filled must be a marker, its first frame and its last frame");
    EXPECT_NE(errorFrom(""), "no error");
    EXPECT_THROW(readCsv("/no/such/file.csv"), std::runtime_error);
}

TEST(Csv, RefusesNamesItCouldNotReadBack) {
    const TempFolder folder;
    Sequence s(1, 2, 100);
    writeCsv(s, folder.path / "a.csv");
    EXPECT_EQ(readCsv(folder.path / "a.csv").markerNames, (std::vector<std::string>{"marker1", "marker2"}));
    s.markerNames = {"a,b", "c"};
    EXPECT_THROW(writeCsv(s, folder.path / "b.csv"), std::invalid_argument);
    s.markerNames = {"a", "a"};
    EXPECT_THROW(writeCsv(s, folder.path / "b.csv"), std::invalid_argument);
}

}  // namespace
}  // namespace datafill
