#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>

namespace datafill {

/// Derives an independent seed for item `index` (SplitMix64).
inline std::uint64_t deriveSeed(std::uint64_t seed, std::uint64_t index) {
    std::uint64_t z = seed + (index + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/// Seeded random numbers. The standard library's distributions differ between
/// implementations, so these are written out to keep the draws portable.
class Random {
public:
    explicit Random(std::uint64_t seed) : engine_(seed) {}

    /// Uniform in [0, 1).
    double unit() { return static_cast<double>(engine_() >> 11) * 0x1.0p-53; }

    double uniform(double low, double high) { return low + (high - low) * unit(); }

    /// Uniform integer in [low, high].
    std::size_t integer(std::size_t low, std::size_t high) {
        return low + static_cast<std::size_t>(unit() * static_cast<double>(high - low + 1));
    }

    /// Standard normal (Box-Muller).
    double normal() {
        return std::sqrt(-2.0 * std::log(1.0 - unit())) * std::cos(2.0 * std::numbers::pi * unit());
    }

private:
    std::mt19937_64 engine_;
};

}  // namespace datafill
