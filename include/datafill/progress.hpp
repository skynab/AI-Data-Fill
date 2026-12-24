#pragma once

#include <exception>
#include <functional>

namespace datafill {

/// Told how far a job has got, from 0 to 1 and never going back. Return false to cancel it.
/// Called often, on the thread doing the work, so return quickly.
using Progress = std::function<bool(double)>;

/// Thrown out of a job when its Progress returns false.
class Cancelled : public std::exception {
public:
    const char* what() const noexcept override { return "cancelled"; }
};

}  // namespace datafill
