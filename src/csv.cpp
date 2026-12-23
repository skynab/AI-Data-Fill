#include "datafill/csv.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>

namespace datafill {
namespace {

std::vector<std::string_view> splitCells(std::string_view line) {
    std::vector<std::string_view> cells;
    for (std::size_t begin = 0;;) {
        const std::size_t comma = line.find(',', begin);
        cells.push_back(line.substr(begin, comma - begin));
        if (comma == std::string_view::npos) return cells;
        begin = comma + 1;
    }
}

/// NaN for an empty cell, nothing if the cell is not a number.
std::optional<float> parseFloat(std::string_view cell) {
    if (cell.empty()) return std::numeric_limits<float>::quiet_NaN();
    const std::string text(cell);  // strtof needs a terminator; from_chars for floats is not available everywhere.
    char* end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (end != text.c_str() + text.size() || std::isinf(value)) return std::nullopt;
    return value;
}

template <typename T>
std::optional<T> parseWhole(std::string_view cell) {
    T value{};
    const auto [end, error] = std::from_chars(cell.data(), cell.data() + cell.size(), value);
    if (error != std::errc{} || end != cell.data() + cell.size()) return std::nullopt;
    return value;
}

void appendNumber(std::string& text, float value) {
    char buffer[32];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);  // Shortest exact form.
    text.append(buffer, result.ptr);
}

}  // namespace

Sequence readCsv(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (file.bad()) throw std::runtime_error("cannot read " + path.string());

    std::size_t lineNumber = 0;
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error(path.string() + ":" + std::to_string(lineNumber) + ": " + why);
    };

    float frameRate = 0;
    std::vector<int> segments;
    std::vector<std::string> names;
    std::vector<float> values;
    std::size_t frames = 0;
    struct FilledLine {
        std::string marker;
        std::size_t first, last, lineNumber;
    };
    std::vector<FilledLine> filledLines;  // Checked at the end, when the markers and length are known.
    for (std::size_t begin = 0; begin < text.size();) {
        const std::size_t newline = std::min(text.find('\n', begin), text.size());
        std::string_view line(text.data() + begin, newline - begin);
        begin = newline + 1;
        ++lineNumber;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        const std::vector<std::string_view> cells = splitCells(line);

        if (names.empty()) {
            if (cells[0] == "# frame_rate") {
                const auto rate = cells.size() == 2 ? parseFloat(cells[1]) : std::nullopt;
                if (!rate || !(*rate > 0)) fail("frame_rate must be one positive number");
                frameRate = *rate;
            } else if (cells[0] == "# segments") {
                for (std::size_t i = 1; i < cells.size(); ++i) {
                    const auto segment = parseWhole<int>(cells[i]);
                    if (!segment) fail("segments must be whole numbers");
                    segments.push_back(*segment);
                }
            } else if (cells[0] == "# filled") {
                const auto first = cells.size() == 4 ? parseWhole<std::size_t>(cells[2]) : std::nullopt;
                const auto last = cells.size() == 4 ? parseWhole<std::size_t>(cells[3]) : std::nullopt;
                if (!first || !last || *first > *last) fail("filled must be a marker, its first frame and its last frame");
                filledLines.push_back({std::string(cells[1]), *first, *last, lineNumber});
            } else if (cells[0] == "frame") {
                if (!(frameRate > 0)) fail("'# frame_rate' must come before the column names");
                if (cells.size() < 4 || cells.size() % 3 != 1) fail("expected 'frame', then x, y and z for each marker");
                std::set<std::string> seen;
                for (std::size_t i = 1; i < cells.size(); i += 3) {
                    const std::string_view x = cells[i];
                    const std::string name(x.substr(0, x.size() < 2 ? 0 : x.size() - 2));
                    if (name.empty() || x != name + ".x" || cells[i + 1] != name + ".y" || cells[i + 2] != name + ".z") {
                        fail("columns " + std::to_string(i + 1) + " to " + std::to_string(i + 3) +
                             " must be NAME.x, NAME.y and NAME.z");
                    }
                    if (!seen.insert(name).second) fail("marker " + name + " appears twice");
                    names.push_back(name);
                }
                if (!segments.empty() && segments.size() != names.size()) fail("segments must have one value per marker");
            } else {
                fail("expected '# frame_rate', '# segments', '# filled' or the column names");
            }
            continue;
        }

        if (cells.size() != names.size() * 3 + 1) {
            fail("expected " + std::to_string(names.size() * 3 + 1) + " cells but found " + std::to_string(cells.size()));
        }
        if (parseWhole<std::size_t>(cells[0]) != frames) fail("expected frame " + std::to_string(frames));
        for (std::size_t i = 1; i < cells.size(); ++i) {
            const auto value = parseFloat(cells[i]);
            if (!value) fail("column " + std::to_string(i + 1) + " is not a usable number");
            values.push_back(*value);
        }
        ++frames;
        for (std::size_t m = 0; m < names.size(); ++m) {
            const float* p = values.data() + values.size() - (names.size() - m) * 3;
            const int missing = std::isnan(p[0]) + std::isnan(p[1]) + std::isnan(p[2]);
            if (missing != 0 && missing != 3) fail("marker " + names[m] + " has only some of its coordinates");
        }
    }
    if (names.empty()) fail("no column names found");

    Sequence sequence(frames, names.size(), frameRate);
    for (std::size_t t = 0; t < frames; ++t) {
        for (std::size_t m = 0; m < names.size(); ++m) {
            const float* p = values.data() + (t * names.size() + m) * 3;
            if (!std::isnan(p[0])) sequence.setPoint(t, m, {p[0], p[1], p[2]});
        }
    }
    for (const FilledLine& line : filledLines) {
        lineNumber = line.lineNumber;
        const auto marker = std::find(names.begin(), names.end(), line.marker);
        if (marker == names.end()) fail("there is no marker " + line.marker);
        if (line.last >= frames) fail("the recording ends before frame " + std::to_string(line.last));
        sequence.alreadyFilled.push_back({static_cast<std::size_t>(marker - names.begin()), line.first, line.last + 1});
    }
    sequence.markerNames = std::move(names);
    sequence.segments = std::move(segments);
    return sequence;
}

void writeCsv(const Sequence& sequence, const std::filesystem::path& path) {
    const std::size_t markers = sequence.markers();
    if (markers == 0) throw std::invalid_argument("cannot write a recording with no markers");
    if (!sequence.markerNames.empty() && sequence.markerNames.size() != markers) {
        throw std::invalid_argument("there must be one marker name per marker");
    }
    if (!sequence.segments.empty() && sequence.segments.size() != markers) {
        throw std::invalid_argument("there must be one segment per marker");
    }
    std::string text = "# frame_rate,";
    appendNumber(text, sequence.frameRate());
    if (!sequence.segments.empty()) {
        text += "\n# segments";
        for (const int segment : sequence.segments) text += "," + std::to_string(segment);
    }
    std::string header = "\nframe";
    std::vector<std::string> names;
    std::set<std::string> seen;
    for (std::size_t m = 0; m < markers; ++m) {
        const std::string name = sequence.markerNames.empty() ? "marker" + std::to_string(m + 1) : sequence.markerNames[m];
        if (name.empty() || name.find_first_of(",\r\n") != std::string::npos || !seen.insert(name).second) {
            throw std::invalid_argument("marker names must be unique, not empty, and free of commas and line breaks");
        }
        for (const char* axis : {".x", ".y", ".z"}) header += "," + name + axis;
        names.push_back(name);
    }
    for (const FilledGap& gap : sequence.alreadyFilled) {
        if (gap.marker >= markers || gap.begin >= gap.end || gap.end > sequence.frames()) {
            throw std::invalid_argument("an already filled gap is outside the recording");
        }
        text += "\n# filled," + names[gap.marker] + "," + std::to_string(gap.begin) + "," + std::to_string(gap.end - 1);
    }
    text += header + '\n';
    for (std::size_t t = 0; t < sequence.frames(); ++t) {
        text += std::to_string(t);
        for (std::size_t m = 0; m < markers; ++m) {
            if (!sequence.valid(t, m)) {
                text += ",,,";
                continue;
            }
            const Vec3 p = sequence.point(t, m);
            if (!isFinite(p)) throw std::invalid_argument("cannot write a measured point that is not finite");
            for (const float value : {p.x, p.y, p.z}) {
                text += ',';
                appendNumber(text, value);
            }
        }
        text += '\n';
    }
    std::ofstream file(path, std::ios::binary);
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    file.close();
    if (!file) throw std::runtime_error("cannot write " + path.string());
}

}  // namespace datafill
