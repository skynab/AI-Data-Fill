#pragma once

#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "datafill/masker.hpp"
#include "datafill/sequence.hpp"

namespace datafill {

// A dataset is a folder of recordings (see csv.hpp). Recordings in the same top-level
// subfolder form one group, normally one subject. A recording directly in the dataset
// folder is a group of its own. Groups are never divided between splits, so the test
// score is always for subjects the model has not seen.

struct RecordingFile {
    std::filesystem::path path;
    std::string group;
};

/// Every .csv file below `folder`, sorted by path.
std::vector<RecordingFile> findRecordings(const std::filesystem::path& folder);

enum class Split { training, validation, test };
const char* toString(Split split);
Split parseSplit(const std::string& name);

using Splits = std::map<std::string, Split>;  ///< By group.

/// Adds groups missing from `splits`, aiming for a tenth each (at least one group) in
/// validation and test. Groups already in `splits` never move, so adding recordings
/// cannot leak test subjects into training.
Splits assignSplits(const std::set<std::string>& groups, Splits splits);

/// Splits are kept in splits.txt in the dataset folder, one "SPLIT GROUP" per line, and
/// can be edited by hand. Returns no splits if there is no such file.
Splits readSplits(const std::filesystem::path& folder);
void writeSplits(const Splits& splits, const std::filesystem::path& folder);

/// Loads the recordings of one split. Throws if a recording has no split yet, if the
/// split is empty, or if recordings differ in markers, marker order or frame rate.
/// Points marked as already filled are loaded as missing.
std::vector<Sequence> loadSplit(const std::filesystem::path& folder, Split split);

/// The gaps of every recording below `folder`, for MaskConfig::patterns. Points marked as
/// already filled count as gaps. Throws if there are none, or if a recording does not have
/// exactly the markers and frame rate given.
std::vector<GapPattern> loadGapPatterns(const std::filesystem::path& folder, const std::vector<std::string>& markerNames, float frameRate);

/// Serves sequences already in memory.
class MemorySource : public SequenceSource {
public:
    explicit MemorySource(std::vector<Sequence> sequences) : sequences_(std::move(sequences)) {}
    std::size_t size() const override { return sequences_.size(); }
    Sequence load(std::size_t index) const override { return sequences_.at(index); }

private:
    std::vector<Sequence> sequences_;
};

}  // namespace datafill
