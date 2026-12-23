#include "datafill/dataset.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>

#include "datafill/csv.hpp"
#include "datafill/random.hpp"

namespace datafill {
namespace {

/// Same on every platform, unlike std::hash.
std::uint64_t hashText(const std::string& text) {
    std::uint64_t hash = 0;
    for (const char c : text) hash = deriveSeed(hash, static_cast<unsigned char>(c));
    return hash;
}

std::filesystem::path splitsPath(const std::filesystem::path& folder) { return folder / "splits.txt"; }

}  // namespace

std::vector<RecordingFile> findRecordings(const std::filesystem::path& folder) {
    if (!std::filesystem::is_directory(folder)) throw std::runtime_error("not a folder: " + folder.string());
    std::vector<RecordingFile> files;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(folder)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".csv") continue;
        const std::filesystem::path relative = entry.path().lexically_relative(folder);
        const bool inSubfolder = relative.has_parent_path();
        files.push_back({entry.path(), inSubfolder ? relative.begin()->string() : relative.stem().string()});
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.path < b.path; });
    return files;
}

const char* toString(Split split) {
    switch (split) {
        case Split::training: return "training";
        case Split::validation: return "validation";
        case Split::test: return "test";
    }
    return "unknown";
}

Split parseSplit(const std::string& name) {
    for (const Split split : {Split::training, Split::validation, Split::test}) {
        if (name == toString(split)) return split;
    }
    throw std::invalid_argument("unknown split '" + name + "': use training, validation or test");
}

Splits assignSplits(const std::set<std::string>& groups, Splits splits) {
    std::vector<std::string> added;
    for (const std::string& group : groups) {
        if (!splits.contains(group)) added.push_back(group);
    }
    // Shuffle by name, so neighbouring names (often one session) are not taken together.
    std::sort(added.begin(), added.end(), [](const std::string& a, const std::string& b) {
        return std::pair(hashText(a), a) < std::pair(hashText(b), b);
    });
    const std::size_t total = splits.size() + added.size(), tenth = std::max<std::size_t>(1, (total + 5) / 10);
    const auto count = [&](Split split) {
        return static_cast<std::size_t>(
            std::count_if(splits.begin(), splits.end(), [&](const auto& entry) { return entry.second == split; }));
    };
    for (const std::string& group : added) {
        Split split = Split::training;
        if (total >= 2 && count(Split::validation) < tenth) split = Split::validation;
        else if (total >= 3 && count(Split::test) < tenth) split = Split::test;
        splits.emplace(group, split);
    }
    return splits;
}

Splits readSplits(const std::filesystem::path& folder) {
    const std::filesystem::path path = splitsPath(folder);
    Splits splits;
    if (!std::filesystem::exists(path)) return splits;
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    std::string line;
    for (std::size_t number = 1; std::getline(file, line); ++number) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const std::string where = path.string() + ":" + std::to_string(number) + ": ";
        const std::size_t space = line.find(' ');
        if (space == std::string::npos || space + 1 == line.size()) throw std::runtime_error(where + "expected 'SPLIT GROUP'");
        Split split;
        try {
            split = parseSplit(line.substr(0, space));
        } catch (const std::invalid_argument& error) {
            throw std::runtime_error(where + error.what());
        }
        if (!splits.emplace(line.substr(space + 1), split).second) throw std::runtime_error(where + "group listed twice");
    }
    if (file.bad()) throw std::runtime_error("cannot read " + path.string());
    return splits;
}

void writeSplits(const Splits& splits, const std::filesystem::path& folder) {
    // Write a new file and swap it in, so a failure cannot lose the existing splits.
    const std::filesystem::path path = splitsPath(folder), temporary = folder / "splits.txt.new";
    std::ofstream file(temporary);
    file << "# Moving a group into training after testing on it makes its test score meaningless.\n";
    for (const auto& [group, split] : splits) file << toString(split) << ' ' << group << '\n';
    file.close();
    if (!file) throw std::runtime_error("cannot write " + temporary.string());
    std::filesystem::rename(temporary, path);
}

std::vector<Sequence> loadSplit(const std::filesystem::path& folder, Split split) {
    const Splits splits = readSplits(folder);
    std::vector<Sequence> sequences;
    std::filesystem::path first;
    for (const RecordingFile& file : findRecordings(folder)) {
        const auto entry = splits.find(file.group);
        if (entry == splits.end()) {
            throw std::runtime_error("'" + file.group + "' has no split yet: run datafill_data --dir " + folder.string());
        }
        if (entry->second != split) continue;
        Sequence sequence = readCsv(file.path);
        if (sequences.empty()) {
            first = file.path;
        } else if (sequence.markerNames != sequences.front().markerNames) {
            throw std::runtime_error(file.path.string() + " does not have the same markers in the same order as " + first.string());
        } else if (sequence.frameRate() != sequences.front().frameRate()) {
            throw std::runtime_error(file.path.string() + " does not have the same frame rate as " + first.string());
        }
        hideAlreadyFilled(sequence);
        sequences.push_back(std::move(sequence));
    }
    if (sequences.empty()) throw std::runtime_error("no " + std::string(toString(split)) + " recordings in " + folder.string());
    return sequences;
}

std::vector<GapPattern> loadGapPatterns(const std::filesystem::path& folder, const std::vector<std::string>& markerNames, float frameRate) {
    std::vector<GapPattern> patterns;
    bool any = false;
    for (const RecordingFile& file : findRecordings(folder)) {
        Sequence sequence = readCsv(file.path);
        if (sequence.markerNames != markerNames) {
            throw std::runtime_error(file.path.string() + " does not have the same markers in the same order as the recordings to hide points in");
        }
        if (sequence.frameRate() != frameRate) {
            throw std::runtime_error(file.path.string() + " does not have the same frame rate as the recordings to hide points in");
        }
        hideAlreadyFilled(sequence);
        patterns.push_back(gapPatternOf(sequence));
        const auto& missing = patterns.back().missing;
        any = any || std::find(missing.begin(), missing.end(), 1) != missing.end();
    }
    if (!any) throw std::runtime_error("no gaps to copy in " + folder.string());
    return patterns;
}

}  // namespace datafill
