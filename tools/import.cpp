// Converts C3D recordings to the project's CSV format.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "datafill/c3d.hpp"
#include "datafill/csv.hpp"
#include "datafill/markers.hpp"
#include "options.hpp"

namespace {

constexpr const char* kUsage =
    "Usage: datafill_import --in PATH --out DIR [options]\n"
    "       datafill_import --in PATH --list-markers FILE\n"
    "Converts C3D recordings to CSV, in millimetres and Y up. Never replaces a file.\n"
    "  --in PATH   a .c3d file, or a folder to search for them\n"
    "  --out DIR   where to write the .csv files; subfolders of --in are kept, so give each\n"
    "              subject its own\n"
    "  --up AXIS   the upward axis of every file: x, y, z, -x, -y or -z (default: what each\n"
    "              file records; many record none, which is an error)\n"
    "  --list-markers FILE  write the names of the markers in the recordings to FILE, to edit\n"
    "              and use with --markers; converts nothing\n"
    "  --markers FILE  keep only the markers in this list, in its order and under its names\n"
    "  --absent WHAT   if a recording lacks a listed marker: error (default) skips the\n"
    "              recording, empty keeps the marker with no positions\n";

bool isC3d(const std::filesystem::path& path) {
    const std::string extension = path.extension().string();
    return extension == ".c3d" || extension == ".C3D";
}

int run(int argc, char** argv) {
    using namespace datafill;
    namespace fs = std::filesystem;
    std::string in, out, listOut, markersPath;
    AbsentMarkers absent = AbsentMarkers::error;
    C3dOptions options;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--in") in = value;
        else if (option == "--out") out = value;
        else if (option == "--up") options.up = value;
        else if (option == "--list-markers") listOut = value;
        else if (option == "--markers") markersPath = value;
        else if (option == "--absent") {
            const std::string what = value;
            if (what == "error") absent = AbsentMarkers::error;
            else if (what == "empty") absent = AbsentMarkers::empty;
            else throw std::invalid_argument("bad value for --absent: " + what);
        }
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (in.empty() || out.empty() == listOut.empty()) {
        throw std::invalid_argument("--in is required, and either --out or --list-markers");
    }
    if (!listOut.empty() && fs::exists(listOut)) throw std::runtime_error(listOut + " already exists");
    std::vector<MarkerChoice> markers;
    if (!markersPath.empty()) markers = readMarkerList(markersPath);

    std::vector<fs::path> files;
    const bool folder = fs::is_directory(in);
    if (folder) {
        for (const auto& entry : fs::recursive_directory_iterator(in)) {
            if (entry.is_regular_file() && isC3d(entry.path())) files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) throw std::runtime_error("no .c3d files in " + in);
    } else {
        if (!fs::is_regular_file(in)) throw std::runtime_error("no such file or folder: " + in);
        files.push_back(in);
    }

    std::size_t failed = 0;
    if (!listOut.empty()) {
        if (options.up.empty()) options.up = "y";  // Names do not depend on it.
        std::vector<std::vector<std::string>> names;
        for (const fs::path& file : files) {
            try {
                const Sequence s = readC3d(file, options).sequence;
                names.emplace_back();
                for (std::size_t m = 0; m < s.markers(); ++m) {
                    std::size_t t = 0;
                    while (t < s.frames() && !s.valid(t, m)) ++t;
                    if (t < s.frames()) names.back().push_back(s.markerNames[m]);  // Never measured: no use to anyone.
                }
            } catch (const std::runtime_error& error) {
                std::fprintf(stderr, "error: %s\n", error.what());
                ++failed;
            }
        }
        if (names.empty()) throw std::runtime_error("no file could be read");
        std::ofstream list(listOut);
        list << draftMarkerList(names);
        list.close();
        if (!list) throw std::runtime_error("cannot write " + listOut);
        std::printf("Listed the markers of %zu of %zu files in %s. Edit it, then use it with --markers\n", names.size(),
                    files.size(), listOut.c_str());
        return failed > 0 ? 1 : 0;
    }

    for (const fs::path& file : files) {
        fs::path target = fs::path(out) / (folder ? file.lexically_relative(in) : file.filename());
        target.replace_extension(".csv");
        try {
            if (fs::exists(target)) throw std::runtime_error(target.string() + " already exists");
            C3dRecording recording = readC3d(file, options);
            if (!markers.empty()) {
                ChosenMarkers chosen;
                try {
                    chosen = chooseMarkers(recording.sequence, markers, absent);
                } catch (const std::runtime_error& error) {
                    throw std::runtime_error(file.string() + ": " + error.what());
                }
                recording.sequence = std::move(chosen.sequence);
                recording.notes.insert(recording.notes.end(), chosen.notes.begin(), chosen.notes.end());
            }
            const Sequence& s = recording.sequence;
            fs::create_directories(target.parent_path());
            writeCsv(s, target);
            const auto missing = std::count(s.validity().begin(), s.validity().end(), std::uint8_t{0});
            std::printf("%s: %zu frames, %zu markers, %g fps, %.2f%% missing\n", target.string().c_str(), s.frames(),
                        s.markers(), static_cast<double>(s.frameRate()),
                        100.0 * static_cast<double>(missing) / static_cast<double>(s.validity().size()));
            if (const std::size_t filled = countAlreadyFilled(s); filled > 0) {
                std::printf("  note: %zu points (%.2f%%) are marked as interpolated; training and scoring will treat them as missing\n",
                            filled, 100.0 * static_cast<double>(filled) / static_cast<double>(s.validity().size()));
            }
            for (const std::string& note : recording.notes) std::printf("  note: %s\n", note.c_str());
        } catch (const std::invalid_argument&) {
            throw;  // A bad option, which would fail for every file.
        } catch (const std::exception& error) {
            std::fprintf(stderr, "error: %s\n", error.what());
            ++failed;
        }
    }
    std::printf("\nConverted %zu of %zu files. Next: datafill_data --dir %s\n", files.size() - failed, files.size(), out.c_str());
    return failed > 0 ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return datafill::runTool(run, argc, argv, kUsage); }
