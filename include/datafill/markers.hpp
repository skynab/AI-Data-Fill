#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "datafill/sequence.hpp"

namespace datafill {

// A marker list says which markers to keep, in what order, and what to call them, so that
// recordings with different markers can go into one dataset. It is a text file with one
// marker per line: its name, then any other names it goes by, separated by commas.
//
//     # Pelvis
//     LASI, L_ASIS, LeftHipFront
//     RASI
//
// Case matters. Blank lines and lines starting with '#' are ignored.

struct MarkerChoice {
    std::string name;
    std::vector<std::string> otherNames;
};

/// Throws std::runtime_error naming the file and line if the list is not valid. No name may
/// appear twice.
std::vector<MarkerChoice> readMarkerList(const std::filesystem::path& path);

/// What to do if a recording lacks a listed marker.
enum class AbsentMarkers {
    error,  ///< Throw std::runtime_error naming every one that is absent.
    empty,  ///< Keep it in its place, missing in every frame.
};

struct ChosenMarkers {
    Sequence sequence;
    std::vector<std::string> notes;  ///< Measured markers left out, and those absent or measured under two names.
};

/// Keeps the listed markers, in the order of the list and under its names. If a recording
/// has a marker under several of its names, the one with the most measured points is used, or
/// the first in the list if they are equal.
ChosenMarkers chooseMarkers(const Sequence& recording, const std::vector<MarkerChoice>& list, AbsentMarkers absent);

/// A list to start from, given the names of the markers measured in each recording. Markers that every
/// recording has are listed; the others are commented out, with how many have them.
std::string draftMarkerList(const std::vector<std::vector<std::string>>& recordings);

}  // namespace datafill
