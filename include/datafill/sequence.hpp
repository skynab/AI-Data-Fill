#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace datafill {

struct Vec3 {
    float x = 0, y = 0, z = 0;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }

float length(Vec3 v);
bool isFinite(Vec3 v);

/// A filled gap: frames [begin, end) of one marker.
struct FilledGap {
    std::size_t marker = 0, begin = 0, end = 0;
};

/// A recording of a fixed set of markers. Positions are in millimetres, Y up.
///
/// Storage is contiguous and frame-major: (frames, markers, 3) for points and
/// (frames, markers) for validity, ready to hand to a tensor library.
class Sequence {
public:
    Sequence() = default;

    /// Every point starts out missing.
    Sequence(std::size_t frames, std::size_t markers, float frameRate);

    std::size_t frames() const { return frames_; }
    std::size_t markers() const { return markers_; }
    float frameRate() const { return frameRate_; }

    bool valid(std::size_t frame, std::size_t marker) const { return valid_[index(frame, marker)] != 0; }

    /// NaN when the point is missing.
    Vec3 point(std::size_t frame, std::size_t marker) const {
        const float* p = &points_[index(frame, marker) * 3];
        return {p[0], p[1], p[2]};
    }

    /// Stores a point and marks it valid.
    void setPoint(std::size_t frame, std::size_t marker, Vec3 p);

    /// Marks a point missing and erases its coordinates.
    void setMissing(std::size_t frame, std::size_t marker);

    const std::vector<float>& points() const { return points_; }
    const std::vector<std::uint8_t>& validity() const { return valid_; }

    /// Optional: one name per marker, or empty.
    std::vector<std::string> markerNames;

    /// Optional: the rigid segment each marker belongs to (-1 for none), or empty.
    std::vector<int> segments;

    /// Optional: points that were filled before we got the recording, so are not measured.
    /// They are valid like any other until hideAlreadyFilled() is called.
    std::vector<FilledGap> alreadyFilled;

private:
    std::size_t index(std::size_t frame, std::size_t marker) const { return frame * markers_ + marker; }

    std::size_t frames_ = 0;
    std::size_t markers_ = 0;
    float frameRate_ = 0;
    std::vector<float> points_;
    std::vector<std::uint8_t> valid_;
};

/// A run of missing frames [begin, end) for one marker.
struct Gap {
    std::size_t begin = 0, end = 0;
};

std::vector<Gap> findGaps(const Sequence& sequence, std::size_t marker);

/// Points in `alreadyFilled` that have a position.
std::size_t countAlreadyFilled(const Sequence& sequence);

/// Makes the points in `alreadyFilled` missing and clears the list. Somebody else's guess is
/// then never taken for the truth, in training or in scoring.
void hideAlreadyFilled(Sequence& sequence);

/// Where sequences come from. Implement this once per file format.
class SequenceSource {
public:
    virtual ~SequenceSource() = default;
    virtual std::size_t size() const = 0;
    virtual Sequence load(std::size_t index) const = 0;
};

}  // namespace datafill
