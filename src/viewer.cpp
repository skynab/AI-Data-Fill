#include "datafill/viewer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>
#include <stdexcept>
#include <string_view>

#include "datafill/fill_checks.hpp"
#include "viewer_page.hpp"  // Generated from viewer_page.html.

namespace datafill {
namespace {

std::string encodeBase64(const void* data, std::size_t size) {
    constexpr char kDigits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::string text;
    text.reserve((size + 2) / 3 * 4);
    for (std::size_t i = 0; i < size; i += 3) {
        const std::size_t left = std::min<std::size_t>(3, size - i);
        std::uint32_t group = 0;
        for (std::size_t k = 0; k < 3; ++k) group = group << 8 | (k < left ? bytes[i + k] : 0u);
        for (std::size_t k = 0; k < 4; ++k) text += k <= left ? kDigits[group >> (18 - 6 * k) & 63] : '=';
    }
    return text;
}

/// A JSON string that is also safe inside a <script> element.
std::string quote(std::string_view text) {
    constexpr char kHex[] = "0123456789abcdef";
    std::string quoted = "\"";
    for (const char c : text) {
        const auto code = static_cast<unsigned char>(c);
        if (code < 0x20 || c == '"' || c == '\\' || c == '<' || c == '>' || c == '&') {
            quoted += "\\u00";
            quoted += kHex[code >> 4];
            quoted += kHex[code & 15];
        } else {
            quoted += c;
        }
    }
    return quoted + '"';
}

template <typename Items, typename Write>
std::string list(const Items& items, const Write& write) {
    std::string text = "[";
    for (const auto& item : items) {
        if (text.size() > 1) text += ',';
        text += write(item);
    }
    return text + ']';
}

void requireMatch(const Sequence& raw, const Sequence& other, const std::string& name) {
    if (raw.markers() != other.markers() || raw.markerNames != other.markerNames) {
        throw std::invalid_argument("the raw and " + name + " recordings have different markers");
    }
    if (raw.frames() != other.frames()) {
        throw std::invalid_argument("the raw recording has " + std::to_string(raw.frames()) + " frames but the " + name +
                                    " one has " + std::to_string(other.frames()));
    }
    if (raw.frameRate() != other.frameRate()) {
        throw std::invalid_argument("the raw and " + name + " recordings have different frame rates");
    }
}

std::string number(double value) {
    char text[32];
    std::snprintf(text, sizeof text, "%.4g", value);
    return text;
}

/// What the page shows about one filled gap: how suspicious it is, how much of it could be
/// checked against other markers, the findings, and its mean and largest true error.
std::string describeGap(const GapCheck& check, const FilledGap& gap, const Sequence& filled, const Sequence* truth) {
    std::string text = "," + number(check.severity) + "," + number(check.supported) + ",[";
    for (const Finding& f : check.findings) {
        if (text.back() != '[') text += ',';
        text += "[" + std::to_string(static_cast<int>(f.kind)) + "," + number(f.value) + "," + number(f.usual) + "," +
                std::to_string(f.frame) + "]";
    }
    text += ']';
    double sum = 0, largest = 0, count = 0;
    for (std::size_t t = gap.begin; truth && t < gap.end; ++t) {
        if (!truth->valid(t, gap.marker)) continue;
        const double error = length(filled.point(t, gap.marker) - truth->point(t, gap.marker));
        sum += error;
        largest = std::max(largest, error);
        ++count;
    }
    return count > 0 ? text + "," + number(sum / count) + "," + number(largest) : text;
}

Sequence crop(const Sequence& source, std::size_t start, std::size_t frames) {
    Sequence part(frames, source.markers(), source.frameRate());
    for (std::size_t t = 0; t < frames; ++t) {
        for (std::size_t m = 0; m < source.markers(); ++m) {
            if (source.valid(start + t, m)) part.setPoint(t, m, source.point(start + t, m));
        }
    }
    part.markerNames = source.markerNames;
    part.segments = source.segments;
    return part;
}

}  // namespace

FillComparison compareFill(const Sequence& raw, const Sequence& filled) {
    requireMatch(raw, filled, "filled");

    FillComparison result;
    const std::size_t markers = raw.markers();
    result.states.resize(raw.frames() * markers, PointState::missing);
    for (std::size_t t = 0; t < raw.frames(); ++t) {
        for (std::size_t m = 0; m < markers; ++m) {
            PointState& state = result.states[t * markers + m];
            if (raw.valid(t, m)) {
                const Vec3 a = raw.point(t, m), b = filled.point(t, m);
                if (!filled.valid(t, m) || a.x != b.x || a.y != b.y || a.z != b.z) ++result.changed;
                if (filled.valid(t, m)) state = PointState::measured;
            } else if (filled.valid(t, m)) {
                state = PointState::filled;
                ++result.filled;
            } else {
                ++result.stillMissing;
            }
        }
    }
    for (std::size_t m = 0; m < markers; ++m) {
        for (const Gap& gap : findGaps(raw, m)) {
            for (std::size_t t = gap.begin; t < gap.end;) {
                const PointState state = result.states[t * markers + m];
                FilledRun run{m, t, t, state};
                while (run.end < gap.end && result.states[run.end * markers + m] == state) ++run.end;
                result.runs.push_back(run);
                t = run.end;
            }
        }
    }
    std::sort(result.runs.begin(), result.runs.end(), [](const FilledRun& a, const FilledRun& b) {
        return a.begin != b.begin ? a.begin < b.begin : a.marker < b.marker;
    });
    return result;
}

std::string viewerPage(const Sequence& raw, const Sequence& filled, const ViewerOptions& options) {
    static_assert(std::endian::native == std::endian::little, "the page reads little-endian numbers");
    const FillComparison whole = compareFill(raw, filled);
    if (options.truth) requireMatch(raw, *options.truth, "true");
    if (options.start >= raw.frames()) throw std::invalid_argument("the first frame to show is past the end of the recording");
    const std::size_t left = raw.frames() - options.start;
    const std::size_t frames = options.frames == 0 ? left : std::min(options.frames, left);
    const Sequence shown = crop(filled, options.start, frames);
    const FillComparison comparison = compareFill(crop(raw, options.start, frames), shown);

    std::vector<FilledGap> gaps;
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> gapAt;  // By marker and first frame.
    for (const FilledRun& run : whole.runs) {
        if (run.state != PointState::filled) continue;
        gapAt[{run.marker, run.begin}] = gaps.size();
        gaps.push_back({run.marker, run.begin, run.end});
    }
    const std::vector<GapCheck> checks = checkFills(raw, filled, gaps);

    std::vector<std::string> names = shown.markerNames;
    for (std::size_t m = names.size(); m < shown.markers(); ++m) names.push_back("marker" + std::to_string(m + 1));

    std::string data = "{\"title\":" + quote(options.title);
    data += ",\"frames\":" + std::to_string(frames) + ",\"firstFrame\":" + std::to_string(options.start);
    data += ",\"totalFrames\":" + std::to_string(raw.frames()) + ",\"frameRate\":" + std::to_string(shown.frameRate());
    data += ",\"changed\":" + std::to_string(whole.changed);
    data += ",\"filled\":" + std::to_string(comparison.filled) + ",\"stillMissing\":" + std::to_string(comparison.stillMissing);
    data += ",\"names\":" + list(names, [](const std::string& name) { return quote(name); });
    data += ",\"segments\":" + list(shown.segments, [](int segment) { return std::to_string(segment); });
    data += ",\"runs\":" + list(comparison.runs, [&](const FilledRun& run) {
        std::string text = "[" + std::to_string(run.marker) + "," + std::to_string(run.begin) + "," +
                           std::to_string(run.end) + "," + std::to_string(static_cast<int>(run.state));
        if (run.state == PointState::filled) {
            // The part shown may start inside the gap: find the last one starting at or before it.
            const std::size_t i = std::prev(gapAt.upper_bound({run.marker, options.start + run.begin}))->second;
            text += describeGap(checks[i], gaps[i], filled, options.truth);
        }
        return text + "]";
    });
    if (options.truth) {
        std::vector<float> truth;  // For filled points only, in order.
        for (std::size_t t = 0; t < frames; ++t) {
            for (std::size_t m = 0; m < shown.markers(); ++m) {
                if (comparison.states[t * shown.markers() + m] != PointState::filled) continue;
                const Vec3 p = options.truth->point(options.start + t, m);
                truth.insert(truth.end(), {p.x, p.y, p.z});
            }
        }
        data += ",\"truth\":\"" + encodeBase64(truth.data(), truth.size() * sizeof(float)) + "\"";
    }
    data += ",\"states\":\"" + encodeBase64(comparison.states.data(), comparison.states.size());
    data += "\",\"points\":\"" + encodeBase64(shown.points().data(), shown.points().size() * sizeof(float)) + "\"}";

    std::string page;
    for (const char* part : kViewerPage) page += part;
    constexpr std::string_view kPlace = "/*DATA*/";
    const std::size_t place = page.find(kPlace);
    if (place == std::string::npos) throw std::logic_error("the viewer page has no place for its data");
    return page.replace(place, kPlace.size(), data);
}

}  // namespace datafill
