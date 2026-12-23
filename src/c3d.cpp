#include "datafill/c3d.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

// Format reference: The C3D File Format User Guide, https://www.c3d.org

namespace datafill {
namespace {

constexpr std::size_t kBlock = 512;
constexpr std::uint8_t kMagic = 0x50;

/// How the computer that wrote the file stored numbers. The values are the file's own codes.
enum class Processor { intel = 84, dec = 85, mips = 86 };

/// The file's bytes. Every read is checked, so a damaged file cannot read out of bounds.
class Bytes {
public:
    explicit Bytes(std::string data) : data_(std::move(data)) {}

    std::size_t size() const { return data_.size(); }
    Processor processor = Processor::intel;

    std::uint8_t byte(std::size_t at) const {
        if (at >= data_.size()) throw std::runtime_error("the file is cut short or damaged");
        return static_cast<std::uint8_t>(data_[at]);
    }
    std::uint16_t word(std::size_t at) const {
        const unsigned a = byte(at), b = byte(at + 1);
        return static_cast<std::uint16_t>(processor == Processor::mips ? a << 8 | b : b << 8 | a);
    }
    float real(std::size_t at) const {
        const std::uint32_t first = word(at), second = word(at + 2);
        // DEC stores the high word first, and its exponent is 2 higher than IEEE's.
        if (processor == Processor::dec) return std::bit_cast<float>(first << 16 | second) / 4;
        return std::bit_cast<float>(processor == Processor::mips ? first << 16 | second : second << 16 | first);
    }
    std::string text(std::size_t at, std::size_t length) const {
        if (at > data_.size() || length > data_.size() - at) throw std::runtime_error("the file is cut short or damaged");
        return data_.substr(at, length);
    }

private:
    std::string data_;
};

std::string upper(std::string text) {
    for (char& c : text) {
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    }
    return text;
}

std::string trim(const std::string& text) {
    constexpr std::string_view kBlank(" \t\r\n\0", 5);
    const std::size_t first = text.find_first_not_of(kBlank);
    return first == std::string::npos ? "" : text.substr(first, text.find_last_not_of(kBlank) - first + 1);
}

struct Parameter {
    int type = 0;  ///< -1 text, 1 byte, 2 whole number, 4 real.
    std::vector<std::size_t> dimensions;
    std::size_t count = 1, data = 0;
};

class Parameters {
public:
    /// Reads the list that starts at `at` and lies before `end`.
    Parameters(const Bytes& bytes, std::size_t at, std::size_t end) : bytes_(bytes) {
        std::map<int, std::string> groups;
        std::vector<std::pair<int, std::pair<std::string, Parameter>>> found;  // Groups can come after their parameters.
        for (at += 4;;) {
            // A negative length marks a locked record.
            const auto nameLength = static_cast<std::size_t>(std::abs(static_cast<std::int8_t>(bytes.byte(at))));
            if (nameLength == 0) break;
            const int id = static_cast<std::int8_t>(bytes.byte(at + 1));
            const std::string name = upper(trim(bytes.text(at + 2, nameLength)));
            const std::size_t link = at + 2 + nameLength, next = bytes.word(link);
            if (id < 0) {
                groups[-id] = name;
            } else {
                Parameter p;
                p.type = static_cast<std::int8_t>(bytes.byte(link + 2));
                const std::size_t dimensions = bytes.byte(link + 3);
                if (dimensions > 7) throw std::runtime_error("the parameter section is damaged");
                for (std::size_t i = 0; i < dimensions; ++i) {
                    p.dimensions.push_back(bytes.byte(link + 4 + i));
                    p.count *= p.dimensions.back();
                }
                p.data = link + 4 + dimensions;
                found.push_back({id, {name, p}});
            }
            if (next == 0) break;
            if (next < 2) throw std::runtime_error("the parameter section is damaged");
            at = link + next;
            if (at >= end) {
                // Seen in real files: a wrong link on the last record, which is itself fine.
                cutShort_ = true;
                break;
            }
        }
        for (auto& [id, entry] : found) {
            if (const auto group = groups.find(id); group != groups.end()) {
                all_.emplace(group->second + ":" + entry.first, entry.second);
            }
        }
    }

    /// Whether the list ended with a link to somewhere outside it, so some may be lost.
    bool cutShort() const { return cutShort_; }

    /// Nothing if there is no such number. Whole numbers are read as unsigned, because
    /// files use them for counts above 32767.
    std::optional<double> number(const std::string& name, std::size_t index = 0) const {
        const auto it = all_.find(name);
        if (it == all_.end() || index >= it->second.count) return std::nullopt;
        const Parameter& p = it->second;
        if (p.type == 1) return bytes_.byte(p.data + index);
        if (p.type == 2) return bytes_.word(p.data + index * 2);
        if (p.type == 4) return static_cast<double>(bytes_.real(p.data + index * 4));
        return std::nullopt;
    }

    /// Empty if there is no such text.
    std::vector<std::string> texts(const std::string& name) const {
        const auto it = all_.find(name);
        if (it == all_.end() || it->second.type != -1) return {};
        const Parameter& p = it->second;
        const std::size_t length = p.dimensions.empty() ? 1 : p.dimensions[0];
        if (length == 0) return {};
        bytes_.text(p.data, p.count);  // Checks the size before making any strings.
        std::vector<std::string> result;
        for (std::size_t i = 0; i < p.count / length; ++i) result.push_back(trim(bytes_.text(p.data + i * length, length)));
        return result;
    }

    /// Long lists continue in NAME2, NAME3 and so on, as one list holds at most 255.
    std::vector<std::string> longList(const std::string& name) const {
        std::vector<std::string> result = texts(name);
        for (int part = 2; all_.contains(name + std::to_string(part)); ++part) {
            const std::vector<std::string> more = texts(name + std::to_string(part));
            result.insert(result.end(), more.begin(), more.end());
        }
        return result;
    }

    std::string text(const std::string& name) const {
        const std::vector<std::string> all = texts(name);
        return all.empty() ? "" : all.front();
    }

private:
    const Bytes& bytes_;
    std::map<std::string, Parameter> all_;
    bool cutShort_ = false;
};

/// Turns the point so that the file's upward axis becomes Y. Always a rotation, never a mirror image.
Vec3 turnUpright(Vec3 p, const std::string& up) {
    if (up == "X") return {-p.y, p.x, p.z};
    if (up == "-X") return {p.y, -p.x, p.z};
    if (up == "-Y") return {p.x, -p.y, -p.z};
    if (up == "Z") return {p.x, p.z, -p.y};
    if (up == "-Z") return {p.x, -p.z, p.y};
    return p;
}

/// "X", "-X" and so on, or empty if it is not an axis.
std::string parseAxis(const std::string& text) {
    std::string axis = upper(trim(text));
    if (!axis.empty() && axis[0] == '+') axis.erase(0, 1);
    const bool known = axis == "X" || axis == "Y" || axis == "Z" || axis == "-X" || axis == "-Y" || axis == "-Z";
    return known ? axis : "";
}

float millimetresPer(const std::string& units, std::vector<std::string>& notes) {
    const std::string name = upper(units);
    if (name.empty()) {
        notes.push_back("no units recorded, so assumed millimetres");
        return 1;
    }
    if (name == "MM" || name == "MILLIMETERS" || name == "MILLIMETRES") return 1;
    if (name == "CM" || name == "CENTIMETERS" || name == "CENTIMETRES") return 10;
    if (name == "M" || name == "METERS" || name == "METRES") return 1000;
    throw std::runtime_error("unknown units '" + units + "'");
}

/// The header counts frames in 16 bits, so programs record longer recordings in various
/// parameters. Believe whichever count matches the size of the file.
std::size_t countFrames(const Bytes& bytes, const Parameters& parameters, std::size_t bytesPerFrame, std::size_t available) {
    std::vector<double> counts;
    const double first = bytes.word(6), last = bytes.word(8);
    const auto wide = [&](const std::string& name) -> std::optional<double> {
        const auto low = parameters.number(name, 0), high = parameters.number(name, 1);
        if (!low || !high) return std::nullopt;
        return *low + *high * 65536;
    };
    const auto start = wide("TRIAL:ACTUAL_START_FIELD"), end = wide("TRIAL:ACTUAL_END_FIELD");
    if (start && end) counts.push_back(*end - *start + 1);
    for (const char* name : {"POINT:LONG_FRAMES", "POINT:FRAMES"}) {
        if (const auto count = parameters.number(name)) counts.push_back(*count);
    }
    // First choice, unless it is full and so may have been cut to fit.
    if (last >= first) counts.insert(last == 65535 ? counts.end() : counts.begin(), last - first + 1);
    // Also rejects NaN. The limit keeps the arithmetic below from overflowing.
    std::erase_if(counts, [](double n) { return !(n >= 1 && n < 4294967296.0); });

    const auto size = [&](double count) { return static_cast<std::size_t>(count) * bytesPerFrame; };
    for (const double count : counts) {
        if (size(count) <= available && available - size(count) < kBlock) return static_cast<std::size_t>(count);
    }
    // No exact match: there may be padding. 65535 can mean "too many to say".
    std::erase_if(counts, [&](double n) { return n >= 65535 && n <= 65536 && size(n) > available; });
    if (counts.empty()) throw std::runtime_error("the file does not say how many frames it has");
    const double most = *std::max_element(counts.begin(), counts.end());
    if (size(most) > available) {
        throw std::runtime_error("the file is cut short: it should have " + std::to_string(static_cast<std::size_t>(most)) +
                                 " frames but has room for " + std::to_string(available / bytesPerFrame));
    }
    // If the header's count is full, a longer recording may have been cut to fit it.
    if (last == 65535 && available - size(most) >= std::max(bytesPerFrame, kBlock)) {
        throw std::runtime_error("the file holds more frames than it says");
    }
    return static_cast<std::size_t>(most);
}

/// Makes names usable in a CSV file and comparable between recordings.
void tidyNames(std::vector<std::string>& names, std::vector<std::string>& notes) {
    std::set<std::string> prefixes;
    for (const std::string& name : names) {
        if (const std::size_t colon = name.find(':'); colon != std::string::npos) prefixes.insert(name.substr(0, colon + 1));
    }
    if (prefixes.size() == 1) {
        const std::string& prefix = *prefixes.begin();
        std::vector<std::string> shorter = names;
        for (std::string& name : shorter) {
            if (name.starts_with(prefix)) name.erase(0, prefix.size());
        }
        if (std::set<std::string>(shorter.begin(), shorter.end()).size() == std::set<std::string>(names.begin(), names.end()).size()) {
            names = std::move(shorter);
        }
    } else if (prefixes.size() > 1) {
        notes.push_back("markers of " + std::to_string(prefixes.size()) + " subjects");
    }

    std::size_t renamed = 0;
    std::set<std::string> taken(names.begin(), names.end()), used;
    for (std::size_t m = 0; m < names.size(); ++m) {
        std::string name = names[m];
        std::replace_if(name.begin(), name.end(), [](char c) { return c == ',' || c == '\r' || c == '\n'; }, '_');
        if (name.empty()) name = "unnamed" + std::to_string(m + 1);
        if (used.contains(name) || (name != names[m] && taken.contains(name))) {
            int copy = 2;
            while (taken.contains(name + "_" + std::to_string(copy))) ++copy;
            name += "_" + std::to_string(copy);
        }
        if (name != names[m]) ++renamed;
        taken.insert(name);
        used.insert(name);
        names[m] = name;
    }
    if (renamed > 0) notes.push_back(std::to_string(renamed) + " markers renamed: their names were empty, repeated or had a comma");
}

std::string prefixOf(const std::string& name) {
    const std::size_t colon = name.find(':');
    return colon == std::string::npos ? "" : name.substr(0, colon + 1);
}

/// Which markers to keep. Some programs write a set of markers for every subject they know,
/// though only one was there. If just one subject was ever measured, the others are left out.
std::vector<std::size_t> withoutEmptySubjects(const std::vector<std::string>& names, const std::vector<std::size_t>& measured) {
    std::set<std::string> present;
    for (std::size_t m = 0; m < names.size(); ++m) {
        if (measured[m] > 0 && !prefixOf(names[m]).empty()) present.insert(prefixOf(names[m]));
    }
    std::vector<std::size_t> kept;
    for (std::size_t m = 0; m < names.size(); ++m) {
        const std::string prefix = prefixOf(names[m]);
        if (present.size() != 1 || prefix.empty() || present.contains(prefix)) kept.push_back(m);
    }
    return kept;
}

C3dRecording parse(Bytes bytes, const std::string& chosenUp) {
    if (bytes.size() < kBlock || bytes.byte(1) != kMagic || bytes.byte(0) == 0) throw std::runtime_error("not a C3D file");
    const std::size_t parameterStart = (bytes.byte(0) - std::size_t{1}) * kBlock;
    const int processor = bytes.byte(parameterStart + 3);
    if (processor < 84 || processor > 86) throw std::runtime_error("unknown number format " + std::to_string(processor));
    bytes.processor = static_cast<Processor>(processor);
    const std::size_t points = bytes.word(2), analog = bytes.word(4);
    if (points == 0) throw std::runtime_error("the file has no markers");
    const float scale = bytes.real(12);
    if (!std::isfinite(scale) || scale == 0) throw std::runtime_error("the file has no usable scale");
    const bool reals = scale < 0;  // The sign says how points are stored.
    const std::size_t wordSize = reals ? 4 : 2, bytesPerFrame = (points * 4 + analog) * wordSize;

    const std::size_t dataBlock = bytes.word(16);
    if (dataBlock < 2 || (dataBlock - 1) * kBlock >= bytes.size()) throw std::runtime_error("the file has no marker data");
    const std::size_t data = (dataBlock - 1) * kBlock;
    const Parameters parameters(bytes, parameterStart, data > parameterStart ? data : bytes.size());
    const std::size_t frames = countFrames(bytes, parameters, bytesPerFrame, bytes.size() - data);

    float rate = static_cast<float>(parameters.number("POINT:RATE").value_or(0));
    if (!std::isfinite(rate) || rate <= 0) rate = bytes.real(20);
    if (!std::isfinite(rate) || rate <= 0) throw std::runtime_error("the file has no usable frame rate");

    C3dRecording result;
    if (parameters.cutShort()) result.notes.push_back("the file's list of settings is damaged at the end, so some may be missing");
    const std::string recordedUp = parseAxis(parameters.text("POINT:Y_SCREEN")), up = chosenUp.empty() ? recordedUp : chosenUp;
    if (up.empty()) throw std::runtime_error("the file does not record which axis is up; it has to be given");
    if (!recordedUp.empty() && recordedUp != up) {
        result.notes.push_back("the file says " + recordedUp + " is up, but " + up + " was used as asked");
    }
    const float unit = millimetresPer(parameters.text("POINT:UNITS"), result.notes);

    // Results that some programs store among the markers.
    std::set<std::string> computed;
    for (const char* kind : {"ANGLES", "FORCES", "MOMENTS", "POWERS", "SCALARS"}) {
        for (const std::string& name : parameters.longList(std::string("POINT:") + kind)) {
            if (!name.empty()) computed.insert(name);
        }
    }
    const std::vector<std::string> labels = parameters.longList("POINT:LABELS");
    std::vector<std::size_t> columns;
    std::vector<std::string> names;
    for (std::size_t p = 0; p < points; ++p) {
        const std::string label = p < labels.size() ? labels[p] : "";
        if (computed.contains(label)) continue;
        columns.push_back(p);
        names.push_back(label);
    }
    if (columns.empty()) throw std::runtime_error("the file has no markers");
    if (columns.size() < points) {
        result.notes.push_back("left out " + std::to_string(points - columns.size()) + " computed results that are not markers");
    }

    Sequence sequence(frames, columns.size(), rate);
    std::vector<std::size_t> zeroResidual(columns.size()), measured(columns.size());
    std::vector<std::vector<FilledGap>> zeroRuns(columns.size());
    for (std::size_t t = 0; t < frames; ++t) {
        for (std::size_t m = 0; m < columns.size(); ++m) {
            const std::size_t at = data + t * bytesPerFrame + columns[m] * 4 * wordSize;
            Vec3 p;
            int status = 0;  // Negative if missing; otherwise the low byte is the residual.
            bool whollyZero = true;  // Some programs store a fraction instead.
            if (reals) {
                p = {bytes.real(at), bytes.real(at + 4), bytes.real(at + 8)};
                const float stored = bytes.real(at + 12);
                if (!(stored >= 0 && stored < 32768)) status = -1;
                else status = static_cast<int>(stored);
                whollyZero = stored == std::floor(stored);
            } else {
                const auto whole = [&](std::size_t i) { return static_cast<float>(static_cast<std::int16_t>(bytes.word(at + i * 2))); };
                p = Vec3{whole(0), whole(1), whole(2)} * scale;
                status = static_cast<std::int16_t>(bytes.word(at + 6));
            }
            if (status < 0 || !isFinite(p) || (p.x == 0 && p.y == 0 && p.z == 0)) continue;
            p = p * unit;
            if (!isFinite(p)) continue;
            sequence.setPoint(t, m, turnUpright(p, up));
            ++measured[m];
            if (whollyZero && (status & 0xff) == 0) {
                ++zeroResidual[m];
                if (zeroRuns[m].empty() || zeroRuns[m].back().end != t) zeroRuns[m].push_back({m, t, t});
                zeroRuns[m].back().end = t + 1;
            }
        }
    }

    if (const std::vector<std::size_t> kept = withoutEmptySubjects(names, measured); kept.size() < columns.size()) {
        result.notes.push_back("left out " + std::to_string(columns.size() - kept.size()) + " markers of subjects that were never measured");
        Sequence smaller(frames, kept.size(), rate);
        for (std::size_t k = 0; k < kept.size(); ++k) {
            const std::size_t m = kept[k];  // Never less than k, so nothing is overwritten before it is read.
            for (std::size_t t = 0; t < frames; ++t) {
                if (sequence.valid(t, m)) smaller.setPoint(t, k, sequence.point(t, m));
            }
            names[k] = names[m];
            zeroResidual[k] = zeroResidual[m];
            measured[k] = measured[m];
            zeroRuns[k] = zeroRuns[m];
            for (FilledGap& run : zeroRuns[k]) run.marker = k;
        }
        names.resize(kept.size());
        sequence = std::move(smaller);
    }
    tidyNames(names, result.notes);

    std::size_t computedMarkers = 0, measuredMarkers = 0;
    for (std::size_t m = 0; m < sequence.markers(); ++m) {
        measuredMarkers += measured[m] > 0;
        if (zeroResidual[m] < measured[m]) {
            sequence.alreadyFilled.insert(sequence.alreadyFilled.end(), zeroRuns[m].begin(), zeroRuns[m].end());
        } else if (measured[m] > 0) {
            ++computedMarkers;
        }
    }
    // If it is every marker, the program just did not record residuals.
    if (computedMarkers > 0 && computedMarkers < measuredMarkers) {
        result.notes.push_back(std::to_string(computedMarkers) + " markers have a residual of 0 throughout, so may be computed rather than measured");
    }
    sequence.markerNames = std::move(names);
    result.sequence = std::move(sequence);
    return result;
}

}  // namespace

C3dRecording readC3d(const std::filesystem::path& path, const C3dOptions& options) {
    const std::string up = parseAxis(options.up);
    if (!options.up.empty() && up.empty()) throw std::invalid_argument("the upward axis must be x, y, z, -x, -y or -z");
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    std::string data{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (file.bad()) throw std::runtime_error("cannot read " + path.string());
    try {
        return parse(Bytes(std::move(data)), up);
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

}  // namespace datafill
