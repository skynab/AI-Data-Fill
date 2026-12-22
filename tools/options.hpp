#pragma once

#include <charconv>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

namespace datafill {

template <typename T>
T parseInteger(const std::string& option, const char* text) {
    T value{};
    const char* end = text + std::strlen(text);
    const auto [stop, error] = std::from_chars(text, end, value);
    if (error != std::errc{} || stop != end) throw std::invalid_argument("bad value for " + option + ": " + text);
    return value;
}

inline double parseReal(const std::string& option, const char* text) {
    std::size_t used = 0;
    double value = 0;
    try {
        value = std::stod(text, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != std::strlen(text)) throw std::invalid_argument("bad value for " + option + ": " + text);
    return value;
}

/// Calls accept(option, value) for each "--option value" pair; it returns false for an
/// unknown option. Returns false if the usage text was asked for, and prints it.
template <typename Accept>
bool parseOptions(int argc, char** argv, const char* usage, const Accept& accept) {
    for (int i = 1; i < argc; i += 2) {
        const std::string option = argv[i];
        if (option == "--help") {
            std::fputs(usage, stdout);
            return false;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + option);
        if (!accept(option, argv[i + 1])) throw std::invalid_argument("unknown option " + option);
    }
    return true;
}

template <typename Run>
int runTool(const Run& run, int argc, char** argv, const char* usage) {
    try {
        return run(argc, argv);
    } catch (const std::invalid_argument& error) {
        std::fprintf(stderr, "error: %s\n%s", error.what(), usage);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
    }
    return 1;
}

}  // namespace datafill
