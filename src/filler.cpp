#include "datafill/filler.hpp"

#include <optional>

namespace datafill {

Sequence Filler::fill(const Sequence& input) const {
    if (input.frames() == 0 || input.markers() == 0) return input;

    // Sequence erases missing points itself, so predict() cannot see hidden values.
    Sequence predicted(input.frames(), input.markers(), input.frameRate());
    predict(input, predicted);

    Sequence result = input;
    for (std::size_t t = 0; t < input.frames(); ++t) {
        for (std::size_t m = 0; m < input.markers(); ++m) {
            if (input.valid(t, m) || !predicted.valid(t, m)) continue;
            const Vec3 p = predicted.point(t, m);
            if (isFinite(p)) result.setPoint(t, m, p);
        }
    }
    return result;
}

void HoldFiller::predict(const Sequence& input, Sequence& output) const {
    for (std::size_t m = 0; m < input.markers(); ++m) {
        std::optional<Vec3> held;
        for (std::size_t t = 0; t < input.frames() && !held; ++t) {
            if (input.valid(t, m)) held = input.point(t, m);
        }
        if (!held) continue;  // Never measured.
        for (std::size_t t = 0; t < input.frames(); ++t) {
            if (input.valid(t, m)) held = input.point(t, m);
            output.setPoint(t, m, *held);
        }
    }
}

}  // namespace datafill
