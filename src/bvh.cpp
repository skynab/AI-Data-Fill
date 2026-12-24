#include "datafill/bvh.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <string_view>

#include "alignment.hpp"
#include "rotations.hpp"

namespace datafill {
namespace {

using Eigen::Quaterniond;
using Eigen::Vector3d;

constexpr double kDegrees = 180 / std::numbers::pi;

[[noreturn]] void fail(const std::string& reason) { throw std::runtime_error("not a usable BVH file: " + reason); }

/// Reads words separated by white space.
class Words {
public:
    explicit Words(const std::string& text) : text_(text) {}

    std::string_view next() {
        skip();
        const std::size_t begin = at_;
        while (at_ < text_.size() && !space(text_[at_])) ++at_;
        if (begin == at_) fail("it ends too soon");
        return text_.substr(begin, at_ - begin);
    }
    /// The rest of the line. Some programs put spaces in joint names.
    std::string_view line() {
        while (at_ < text_.size() && (text_[at_] == ' ' || text_[at_] == '\t')) ++at_;
        const std::size_t begin = at_;
        while (at_ < text_.size() && text_[at_] != '\n' && text_[at_] != '\r') ++at_;
        std::size_t end = at_;
        while (end > begin && space(text_[end - 1])) --end;
        return text_.substr(begin, end - begin);
    }
    void expect(std::string_view word) {
        const std::string_view found = next();
        if (found != word) fail("expected " + std::string(word) + " but found " + std::string(found.substr(0, 40)));
    }
    double number() {
        std::string_view word = next();
        if (word.front() == '+') word.remove_prefix(1);
        // Not from_chars, which some standard libraries lack for real numbers. The text ends in a
        // null, and strtod stops at white space.
        char* stop = nullptr;
        const double value = std::strtod(word.data(), &stop);
        if (stop != word.data() + word.size() || !std::isfinite(value)) {
            fail("expected a number but found " + std::string(word.substr(0, 40)));
        }
        return value;
    }
    std::size_t count(std::size_t most) {
        const double value = number();
        if (value < 0 || value != std::floor(value) || value > static_cast<double>(most)) fail("a count is out of range");
        return static_cast<std::size_t>(value);
    }
    bool finished() {
        skip();
        return at_ == text_.size();
    }
    std::size_t place() const { return at_; }

private:
    std::string_view text_;
    std::size_t at_ = 0;

    static bool space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
    void skip() {
        while (at_ < text_.size() && space(text_[at_])) ++at_;
    }
};

constexpr std::array<std::string_view, 6> kChannels{"Xposition", "Yposition", "Zposition", "Xrotation", "Yrotation", "Zrotation"};

/// Channel values in degrees, in file order, that give `rotation`; the ones closest to `near`.
std::array<double, 3> toAngles(const Quaterniond& rotation, const std::array<std::size_t, 3>& axes, const std::array<double, 3>& near) {
    const Eigen::Matrix3d r = rotation.toRotationMatrix();
    const auto i = static_cast<Eigen::Index>(axes[0]), j = static_cast<Eigen::Index>(axes[1]), k = static_cast<Eigen::Index>(axes[2]);
    const double sign = (axes[1] + 3 - axes[0]) % 3 == 1 ? 1 : -1;
    // r = R_i(a) R_j(b) R_k(c)
    const double b = std::asin(std::clamp(sign * r(i, k), -1.0, 1.0));
    std::array<double, 3> best{};
    double bestDistance = -1;
    const auto offer = [&](double a, double middle, double c) {
        std::array<double, 3> angles{a * kDegrees, middle * kDegrees, c * kDegrees};
        double distance = 0;
        for (std::size_t n = 0; n < 3; ++n) {
            angles[n] += 360 * std::round((near[n] - angles[n]) / 360);
            distance += std::abs(angles[n] - near[n]);
        }
        if (bestDistance < 0 || distance < bestDistance) {
            best = angles;
            bestDistance = distance;
        }
    };
    if (std::hypot(r(i, i), r(i, j)) < 1e-7) {
        // The first and last axes line up, so only their sum matters. Keep the last as it was.
        const double c = near[2] / kDegrees;
        offer(sign * std::atan2(r(k, j), r(j, j)) - (r(i, k) > 0 ? c : -c), b, c);
        return best;
    }
    const double a = std::atan2(-sign * r(j, k), r(k, k)), c = std::atan2(-sign * r(i, j), r(i, i));
    offer(a, b, c);
    offer(a + std::numbers::pi, std::numbers::pi - b, c + std::numbers::pi);
    return best;
}

}  // namespace

Bvh readBvh(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open " + path);
    const std::string text{std::istreambuf_iterator<char>(stream), {}};
    Words words(text);
    Bvh file;
    words.expect("HIERARCHY");
    std::vector<int> open;  // Joints whose braces are open; -1 for an end site.
    std::string_view word = words.next();
    for (; word != "MOTION"; word = words.next()) {
        if (word == "ROOT" || word == "JOINT") {
            if ((word == "ROOT") != open.empty()) fail("a joint is in the wrong place");
            if (!open.empty() && open.back() < 0) fail("an end site has a joint");
            Bvh::Joint joint;
            joint.name = words.line();
            joint.parent = open.empty() ? -1 : open.back();
            joint.firstValue = file.valuesPerFrame;
            words.expect("{");
            open.push_back(static_cast<int>(file.joints.size()));
            file.joints.push_back(std::move(joint));
        } else if (word == "End") {
            words.expect("Site");
            words.expect("{");
            open.push_back(-1);
        } else if (word == "OFFSET") {
            std::array<double, 3> offset{};
            for (double& v : offset) v = words.number();
            if (open.empty()) fail("an offset is in the wrong place");
            if (open.back() >= 0) file.joints[static_cast<std::size_t>(open.back())].offset = offset;
        } else if (word == "CHANNELS") {
            if (open.empty() || open.back() < 0) fail("channels are in the wrong place");
            Bvh::Joint& joint = file.joints[static_cast<std::size_t>(open.back())];
            if (!joint.channels.empty() || static_cast<std::size_t>(open.back()) + 1 != file.joints.size()) fail("channels are in the wrong place");
            for (std::size_t n = words.count(6); n > 0; --n) {
                const std::string_view name = words.next();
                const auto found = std::find(kChannels.begin(), kChannels.end(), name);
                if (found == kChannels.end()) fail("unknown channel " + std::string(name.substr(0, 40)));
                joint.channels.push_back(static_cast<std::size_t>(found - kChannels.begin()));
            }
            joint.firstValue = file.valuesPerFrame;
            file.valuesPerFrame += joint.channels.size();
        } else if (word == "}") {
            if (open.empty()) fail("there is a } too many");
            open.pop_back();
        } else {
            fail("unexpected " + std::string(word.substr(0, 40)));
        }
    }
    if (!open.empty()) fail("a } is missing");
    if (file.valuesPerFrame == 0) fail("it has no channels");
    file.hierarchy = text.substr(0, words.place() - word.size());
    words.expect("Frames:");
    file.frames = words.count(text.size());
    words.expect("Frame");
    words.expect("Time:");
    file.frameSeconds = words.number();
    if (!(file.frameSeconds > 0)) fail("the frame time must be positive");
    if (file.frames > text.size() / file.valuesPerFrame) fail("it ends too soon");
    file.values.resize(file.frames * file.valuesPerFrame);
    for (double& v : file.values) v = words.number();
    if (!words.finished()) fail("there is more data than its frame count says");
    return file;
}

void writeBvh(const Bvh& file, const std::string& path) {
    if (std::filesystem::exists(path)) throw std::runtime_error(path + " already exists");
    std::string text = file.hierarchy;
    std::array<char, 32> buffer{};
    const auto add = [&](double value) {
        const auto end = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value).ptr;  // The shortest exact form.
        text.append(buffer.data(), end);
    };
    text += "MOTION\nFrames: " + std::to_string(file.frames) + "\nFrame Time: ";
    add(file.frameSeconds);
    for (std::size_t i = 0; i < file.values.size(); ++i) {
        text += i % file.valuesPerFrame == 0 ? '\n' : ' ';
        add(file.values[i]);
    }
    text += '\n';
    std::ofstream stream(path, std::ios::binary);
    stream.write(text.data(), static_cast<std::streamsize>(text.size()));
    stream.close();
    if (!stream) throw std::runtime_error("cannot write " + path);
}

double guessUnitMm(const Bvh& file) {
    // The longest chain from the root, about the length of a leg and foot or the spine and an arm.
    std::vector<double> reach;
    double longest = 0;
    for (const Bvh::Joint& joint : file.joints) {
        const double own = joint.parent < 0 ? 0 : std::hypot(joint.offset[0], joint.offset[1], joint.offset[2]);
        reach.push_back(own + (joint.parent < 0 ? 0 : reach[static_cast<std::size_t>(joint.parent)]));
        longest = std::max(longest, reach.back());
    }
    double best = 1;
    for (const double unit : {1.0, 10.0, 1000.0}) {
        const auto off = [&](double u) { return std::abs(std::log(std::max(longest, 1e-9) * u / 1100)); };
        if (off(unit) < off(best)) best = unit;
    }
    return best;
}

BoneMotion toMotion(const Bvh& file, double unitMm) {
    BoneMotion motion;
    motion.frameRate = static_cast<float>(1 / file.frameSeconds);
    motion.frames = file.frames;
    for (const Bvh::Joint& joint : file.joints) motion.bones.push_back({joint.name, joint.parent});
    for (std::size_t t = 0; t < file.frames; ++t) {
        for (const Bvh::Joint& joint : file.joints) {
            std::array<double, 3> position = joint.offset;  // Position channels replace the offset.
            Quaterniond rotation = Quaterniond::Identity();
            for (std::size_t c = 0; c < joint.channels.size(); ++c) {
                const double value = file.values[t * file.valuesPerFrame + joint.firstValue + c];
                const std::size_t channel = joint.channels[c];
                if (channel < 3) position[channel] = value;
                else rotation = rotation * Eigen::AngleAxisd(value / kDegrees, Vector3d::Unit(static_cast<Eigen::Index>(channel - 3)));
            }
            motion.positions.push_back(fromEigen(Vector3d(Vector3d(position[0], position[1], position[2]) * unitMm)));
            motion.rotations.push_back(fromEigen(rotation.normalized()));
        }
    }
    return motion;
}

void applyRepair(Bvh& file, const BoneMotion& motion, const BoneRepair& repair, double unitMm) {
    if (motion.frames != file.frames || motion.bones.size() != file.joints.size() || repair.end > file.frames) {
        throw std::invalid_argument("the repair is not for this file");
    }
    for (const std::size_t b : repair.bones) {
        const Bvh::Joint& joint = file.joints.at(b);
        std::array<std::size_t, 3> axes{}, places{}, positions{};
        std::size_t turns = 0, moves = 0;
        for (std::size_t c = 0; c < joint.channels.size(); ++c) {
            if (joint.channels[c] < 3) {
                positions[joint.channels[c]] = c;
                ++moves;
            } else if (turns < 3) {
                axes[turns] = joint.channels[c] - 3;
                places[turns++] = c;
            }
        }
        if (turns != 3 || axes[0] == axes[1] || axes[1] == axes[2] || axes[0] == axes[2]) {
            throw std::invalid_argument(joint.name + " cannot be repaired: it needs X, Y and Z rotation channels");
        }
        if (joint.parent < 0 && moves != 3) throw std::invalid_argument(joint.name + " cannot be repaired: it has no position channels");
        const auto value = [&](std::size_t t, std::size_t c) -> double& { return file.values[t * file.valuesPerFrame + joint.firstValue + c]; };
        for (std::size_t t = repair.begin; t < repair.end; ++t) {
            // Follow on from the last frame, so that angles do not jump by a whole turn.
            const std::size_t last = t > 0 ? t - 1 : std::min(repair.end, file.frames - 1);
            const std::array<double, 3> near{value(last, places[0]), value(last, places[1]), value(last, places[2])};
            const std::size_t i = motion.index(t, b);
            const std::array<double, 3> angles = toAngles(toEigen(motion.rotations[i]), axes, near);
            for (std::size_t n = 0; n < 3; ++n) value(t, places[n]) = angles[n];
            if (joint.parent >= 0) continue;
            const Vec3 p = motion.positions[i];
            value(t, positions[0]) = p.x / unitMm;
            value(t, positions[1]) = p.y / unitMm;
            value(t, positions[2]) = p.z / unitMm;
        }
    }
}

}  // namespace datafill
