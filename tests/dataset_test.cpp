#include "datafill/dataset.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "temp_folder.hpp"

namespace datafill {
namespace {

const std::string kRecording = "# frame_rate,120\nframe,A.x,A.y,A.z\n0,1,2,3\n";

std::set<std::string> names(int count) {
    std::set<std::string> result;
    for (int i = 0; i < count; ++i) result.insert("subject" + std::to_string(i));
    return result;
}

long countOf(const Splits& splits, Split split) {
    return std::count_if(splits.begin(), splits.end(), [&](const auto& entry) { return entry.second == split; });
}

TEST(Dataset, GroupsRecordingsByTopFolder) {
    const TempFolder folder;
    folder.write("anna/day1/walk.csv", kRecording);
    folder.write("anna/run.csv", kRecording);
    folder.write("loose.csv", kRecording);
    folder.write("notes.txt", "ignored");
    const auto files = findRecordings(folder.path);
    ASSERT_EQ(files.size(), 3u);
    EXPECT_EQ(files[0].group, "anna");
    EXPECT_EQ(files[1].group, "anna");
    EXPECT_EQ(files[2].group, "loose");
}

TEST(Dataset, GivesEverySplitAGroupWhenThereAreEnough) {
    EXPECT_EQ(countOf(assignSplits(names(1), {}), Split::training), 1);
    const Splits three = assignSplits(names(3), {});
    for (const Split split : {Split::training, Split::validation, Split::test}) EXPECT_EQ(countOf(three, split), 1);
    const Splits forty = assignSplits(names(40), {});
    EXPECT_EQ(countOf(forty, Split::validation), 4);
    EXPECT_EQ(countOf(forty, Split::test), 4);
}

TEST(Dataset, AddingGroupsNeverMovesExistingOnes) {
    const Splits before = assignSplits(names(12), {});
    const Splits after = assignSplits(names(60), before);
    EXPECT_EQ(after.size(), 60u);
    for (const auto& [group, split] : before) EXPECT_EQ(after.at(group), split);
    EXPECT_EQ(countOf(after, Split::test), 6);
}

TEST(Dataset, SplitsSurviveSavingAndRejectMistakes) {
    const TempFolder folder;
    EXPECT_TRUE(readSplits(folder.path).empty());
    const Splits splits{{"a person", Split::test}, {"b", Split::training}};
    writeSplits(splits, folder.path);
    EXPECT_EQ(readSplits(folder.path), splits);
    for (const char* bad : {"tset a\n", "test\n", "test a\ntraining a\n"}) {
        folder.write("splits.txt", bad);
        EXPECT_THROW(readSplits(folder.path), std::runtime_error) << bad;
    }
}

TEST(Dataset, LoadsOnlyTheRequestedSplit) {
    const TempFolder folder;
    folder.write("a.csv", kRecording);
    folder.write("b.csv", kRecording + "1,1,2,3\n");
    EXPECT_THROW(loadSplit(folder.path, Split::training), std::runtime_error);  // No splits yet.
    folder.write("splits.txt", "training a\ntest b\n");
    const auto test = loadSplit(folder.path, Split::test);
    ASSERT_EQ(test.size(), 1u);
    EXPECT_EQ(test[0].frames(), 2u);
    EXPECT_THROW(loadSplit(folder.path, Split::validation), std::runtime_error);  // Empty.
}

TEST(Dataset, LoadsAlreadyFilledPointsAsMissing) {
    const TempFolder folder;
    folder.write("splits.txt", "training a\n");
    folder.write("a.csv", "# filled,A,1,2\n" + kRecording + "1,1,2,3\n2,1,2,3\n3,1,2,3\n");
    const Sequence s = loadSplit(folder.path, Split::training).at(0);
    EXPECT_EQ(s.validity(), (std::vector<std::uint8_t>{1, 0, 0, 1}));
    EXPECT_TRUE(std::isnan(s.point(1, 0).x));
    EXPECT_TRUE(s.alreadyFilled.empty());
}

TEST(Dataset, LoadsGapPatterns) {
    const TempFolder folder;
    folder.write("a.csv", "# filled,A,1,1\n" + kRecording + "1,1,2,3\n2,,,\n3,1,2,3\n");
    const auto patterns = loadGapPatterns(folder.path, {"A"}, 120);
    ASSERT_EQ(patterns.size(), 1u);
    EXPECT_EQ(patterns[0].missing, (std::vector<std::uint8_t>{0, 1, 1, 0}));
    EXPECT_THROW(loadGapPatterns(folder.path, {"B"}, 120), std::runtime_error);
    EXPECT_THROW(loadGapPatterns(folder.path, {"A"}, 100), std::runtime_error);
    folder.write("a.csv", kRecording);
    EXPECT_THROW(loadGapPatterns(folder.path, {"A"}, 120), std::runtime_error);  // No gaps.
}

TEST(Dataset, RejectsRecordingsThatDoNotMatch) {
    const TempFolder folder;
    folder.write("splits.txt", "training a\ntraining b\n");
    folder.write("a.csv", kRecording);
    folder.write("b.csv", "# frame_rate,120\nframe,B.x,B.y,B.z\n");
    EXPECT_THROW(loadSplit(folder.path, Split::training), std::runtime_error);
    folder.write("b.csv", "# frame_rate,100\nframe,A.x,A.y,A.z\n");
    EXPECT_THROW(loadSplit(folder.path, Split::training), std::runtime_error);
}

}  // namespace
}  // namespace datafill
