#pragma once

#include <string>

#include "datafill/sequence.hpp"

namespace datafill {

/// Base class for every gap-filling method, baseline or model.
///
/// fill() enforces the two project-wide guarantees, so methods cannot break them:
///  - measured points are returned bit-for-bit unchanged;
///  - predict() never sees coordinates stored behind a missing point.
class Filler {
public:
    virtual ~Filler() = default;
    virtual std::string name() const = 0;

    /// Returns `input` with missing points filled. A point the method could not
    /// predict stays missing.
    Sequence fill(const Sequence& input) const;

protected:
    /// `input` has NaN at every missing point. `output` starts with every point
    /// missing; set the ones you can predict. Anything written over a measured
    /// point is ignored.
    virtual void predict(const Sequence& input, Sequence& output) const = 0;
};

/// Trivial reference method: repeats the marker's last measured position, or its
/// first one when the gap starts the sequence.
class HoldFiller : public Filler {
public:
    std::string name() const override { return "hold"; }

protected:
    void predict(const Sequence& input, Sequence& output) const override;
};

}  // namespace datafill
