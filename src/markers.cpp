#include "datafill/markers.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>

namespace datafill {
namespace {

std::string trimmed(std::string_view text) {
    const std::size_t begin = text.find_first_not_of(" \t\r");
    if (begin == std::string_view::npos) return "";
    return std::string(text.substr(begin, text.find_last_not_of(" \t\r") - begin + 1));
}

std::string joined(const std::vector<std::string>& names) {
    std::string text;
    for (const std::string& name : names) text += (text.empty() ? "" : ", ") + name;
    return text;
}

}  // namespace

std::vector<MarkerChoice> readMarkerList(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    std::vector<MarkerChoice> list;
    std::set<std::string> seen;
    std::string line;
    for (std::size_t number = 1; std::getline(file, line); ++number) {
        line = trimmed(line);
        if (line.empty() || line[0] == '#') continue;
        const auto fail = [&](const std::string& why) {
            throw std::runtime_error(path.string() + ":" + std::to_string(number) + ": " + why);
        };
        std::vector<std::string> names;
        for (std::size_t begin = 0; begin != std::string::npos;) {
            const std::size_t comma = line.find(',', begin);
            names.push_back(trimmed(std::string_view(line).substr(begin, comma - begin)));
            begin = comma == std::string::npos ? comma : comma + 1;
            if (names.back().empty()) fail("a name is empty");
            if (!seen.insert(names.back()).second) fail("marker " + names.back() + " appears twice");
        }
        list.push_back({names.front(), {names.begin() + 1, names.end()}});
    }
    if (file.bad()) throw std::runtime_error("cannot read " + path.string());
    if (list.empty()) throw std::runtime_error(path.string() + " lists no markers");
    return list;
}

ChosenMarkers chooseMarkers(const Sequence& recording, const std::vector<MarkerChoice>& list, AbsentMarkers absent) {
    if (list.empty()) throw std::invalid_argument("the marker list is empty");
    if (recording.markerNames.size() != recording.markers()) throw std::invalid_argument("the recording's markers have no names");
    std::map<std::string, std::size_t> columns;
    for (std::size_t m = 0; m < recording.markers(); ++m) columns.emplace(recording.markerNames[m], m);

    std::vector<std::size_t> measured(recording.markers());
    for (std::size_t t = 0; t < recording.frames(); ++t) {
        for (std::size_t m = 0; m < recording.markers(); ++m) measured[m] += recording.valid(t, m);
    }

    ChosenMarkers result;
    std::vector<std::optional<std::size_t>> sources;
    std::vector<std::string> names, notFound;
    std::set<std::size_t> used;
    for (const MarkerChoice& choice : list) {
        std::optional<std::size_t> source;
        std::vector<std::string> candidates{choice.name};
        candidates.insert(candidates.end(), choice.otherNames.begin(), choice.otherNames.end());
        std::size_t withPoints = 0;
        for (const std::string& name : candidates) {
            const auto column = columns.find(name);
            if (column == columns.end()) continue;
            withPoints += measured[column->second] > 0;
            if (!source || measured[column->second] > measured[*source]) source = column->second;
        }
        if (withPoints > 1) {
            result.notes.push_back("used " + recording.markerNames[*source] + " for " + choice.name + ", though it has points under " +
                                   std::to_string(withPoints) + " names");
        }
        if (source) used.insert(*source);
        else notFound.push_back(choice.name);
        sources.push_back(source);
        names.push_back(choice.name);
    }
    if (notFound.size() == list.size()) throw std::runtime_error("the recording has none of the listed markers");
    if (!notFound.empty()) {
        if (absent == AbsentMarkers::error) throw std::runtime_error("the recording lacks these listed markers: " + joined(notFound));
        result.notes.push_back("left empty, because the recording lacks them: " + joined(notFound));
    }
    std::vector<std::string> dropped;
    for (std::size_t m = 0; m < recording.markers(); ++m) {
        if (measured[m] > 0 && !used.contains(m)) dropped.push_back(recording.markerNames[m]);
    }
    if (!dropped.empty()) result.notes.push_back("left out " + std::to_string(dropped.size()) + " markers: " + joined(dropped));

    Sequence chosen(recording.frames(), list.size(), recording.frameRate());
    chosen.markerNames = std::move(names);
    if (!recording.segments.empty()) chosen.segments.assign(list.size(), -1);
    for (std::size_t m = 0; m < sources.size(); ++m) {
        if (!sources[m]) continue;
        const std::size_t source = *sources[m];
        for (std::size_t t = 0; t < recording.frames(); ++t) {
            if (recording.valid(t, source)) chosen.setPoint(t, m, recording.point(t, source));
        }
        if (!recording.segments.empty()) chosen.segments[m] = recording.segments[source];
        for (const FilledGap& gap : recording.alreadyFilled) {
            if (gap.marker == source) chosen.alreadyFilled.push_back({m, gap.begin, gap.end});
        }
    }
    result.sequence = std::move(chosen);
    return result;
}

std::string draftMarkerList(const std::vector<std::vector<std::string>>& recordings) {
    std::vector<std::string> order;  // As first seen, which usually keeps body parts together.
    std::map<std::string, std::size_t> counts;
    for (const std::vector<std::string>& names : recordings) {
        for (const std::string& name : std::set<std::string>(names.begin(), names.end())) ++counts[name];
        for (const std::string& name : names) {
            if (std::find(order.begin(), order.end(), name) == order.end()) order.push_back(name);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](const auto& a, const auto& b) { return counts[a] > counts[b]; });

    const std::string total = std::to_string(recordings.size());
    std::string text =
        "# Markers to keep, one per line, in the order they will have in the dataset.\n"
        "# If a marker has other names in some recordings, add them after it: LASI, L_ASIS\n"
        "# Lines starting with # are ignored. Remove the # to keep a marker.\n";
    std::size_t previous = 0;
    for (const std::string& name : order) {
        const std::size_t count = counts[name];
        if (count != previous) text += "\n# In " + std::to_string(count) + " of " + total + " recordings:\n";
        previous = count;
        text += (count == recordings.size() ? "" : "#") + name + "\n";
    }
    return text;
}

}  // namespace datafill
