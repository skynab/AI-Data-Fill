#include "datafill/markers.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

#include "temp_folder.hpp"

namespace datafill {
namespace {

/// Marker m is at x = m in every frame.
Sequence recording(const std::vector<std::string>& names) {
    Sequence s(3, names.size(), 100);
    for (std::size_t t = 0; t < 3; ++t) {
        for (std::size_t m = 0; m < names.size(); ++m) s.setPoint(t, m, {static_cast<float>(m), 1, 2});
    }
    s.markerNames = names;
    return s;
}

std::string errorFrom(const std::string& text) {
    const TempFolder folder;
    try {
        readMarkerList(folder.write("list.txt", text));
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        return message.substr(message.find("list.txt"));
    }
    return "no error";
}

TEST(Markers, ReadsAList) {
    const TempFolder folder;
    const auto list = readMarkerList(folder.write("list.txt", "# Pelvis\r\n\r\n LASI , L ASIS,Hip:1\r\nRASI"));
    ASSERT_EQ(list.size(), 2u);
    EXPECT_EQ(list[0].name, "LASI");
    EXPECT_EQ(list[0].otherNames, (std::vector<std::string>{"L ASIS", "Hip:1"}));
    EXPECT_EQ(list[1].name, "RASI");
    EXPECT_TRUE(list[1].otherNames.empty());
}

TEST(Markers, RejectsABadList) {
    EXPECT_EQ(errorFrom("A\nB, A\n"), "list.txt:2: marker A appears twice");
    EXPECT_EQ(errorFrom("A,,B\n"), "list.txt:1: a name is empty");
    EXPECT_EQ(errorFrom("A,\n"), "list.txt:1: a name is empty");
    EXPECT_EQ(errorFrom("# only a comment\n"), "list.txt lists no markers");
    EXPECT_THROW(readMarkerList("/no/such/list.txt"), std::runtime_error);
}

TEST(Markers, PicksOrdersAndRenames) {
    Sequence s = recording({"extra", "R", "old L"});
    s.setMissing(1, 2);
    s.segments = {0, 5, 6};
    s.alreadyFilled = {{0, 0, 1}, {2, 2, 3}};
    const ChosenMarkers chosen = chooseMarkers(s, {{"L", {"other", "old L"}}, {"R", {}}}, AbsentMarkers::error);
    const Sequence& c = chosen.sequence;
    EXPECT_EQ(c.markerNames, (std::vector<std::string>{"L", "R"}));
    EXPECT_EQ(c.frameRate(), 100);
    EXPECT_EQ(c.segments, (std::vector<int>{6, 5}));
    EXPECT_EQ(c.point(0, 0).x, 2);
    EXPECT_EQ(c.point(0, 1).x, 1);
    EXPECT_FALSE(c.valid(1, 0));
    EXPECT_TRUE(c.valid(1, 1));
    ASSERT_EQ(c.alreadyFilled.size(), 1u);  // The one on a dropped marker goes with it.
    EXPECT_EQ(c.alreadyFilled[0].marker, 0u);
    EXPECT_EQ(c.alreadyFilled[0].begin, 2u);
    EXPECT_EQ(chosen.notes, (std::vector<std::string>{"left out 1 markers: extra"}));
}

TEST(Markers, AbsentMarkersAreAnErrorOrEmpty) {
    const Sequence s = recording({"A"});
    const std::vector<MarkerChoice> list{{"B", {}}, {"A", {}}, {"C", {}}};
    try {
        chooseMarkers(s, list, AbsentMarkers::error);
        FAIL();
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "the recording lacks these listed markers: B, C");
    }
    const Sequence c = chooseMarkers(s, list, AbsentMarkers::empty).sequence;
    EXPECT_EQ(c.validity(), (std::vector<std::uint8_t>{0, 1, 0, 0, 1, 0, 0, 1, 0}));
    // A recording with none of them is the wrong recording or the wrong list.
    EXPECT_THROW(chooseMarkers(s, {{"B", {}}}, AbsentMarkers::empty), std::runtime_error);
}

TEST(Markers, NameWithTheMostPointsWins) {
    Sequence s = recording({"A", "old"});
    s.setMissing(1, 0);
    const ChosenMarkers chosen = chooseMarkers(s, {{"A", {"old"}}}, AbsentMarkers::error);
    EXPECT_EQ(chosen.sequence.point(1, 0).x, 1);
    EXPECT_EQ(chosen.notes.front(), "used old for A, though it has points under 2 names");
    // An empty copy is not worth a note.
    for (std::size_t t = 0; t < 3; ++t) s.setMissing(t, 0);
    EXPECT_EQ(chooseMarkers(s, {{"A", {"old"}}}, AbsentMarkers::error).notes, std::vector<std::string>{});
}

TEST(Markers, FirstListedNameWinsATie) {
    const ChosenMarkers chosen = chooseMarkers(recording({"old", "A"}), {{"A", {"old"}}}, AbsentMarkers::error);
    EXPECT_EQ(chosen.sequence.point(0, 0).x, 1);
    EXPECT_EQ(chosen.notes.front(), "used A for A, though it has points under 2 names");
}

TEST(Markers, DraftListsTheSharedMarkers) {
    const std::string draft = draftMarkerList({{"B", "X", "A"}, {"A", "B"}, {"A", "B", "Y", "X"}});
    EXPECT_NE(draft.find("# In 3 of 3 recordings:\nB\nA\n\n# In 2 of 3 recordings:\n#X\n\n# In 1 of 3 recordings:\n#Y\n"), std::string::npos)
        << draft;
    const TempFolder folder;
    EXPECT_EQ(readMarkerList(folder.write("list.txt", draft)).size(), 2u);
}

}  // namespace
}  // namespace datafill
