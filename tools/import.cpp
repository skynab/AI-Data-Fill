// Converts C3D recordings to the project's CSV format.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "datafill/c3d.hpp"
#include "datafill/csv.hpp"
#include "options.hpp"

namespace {

constexpr const char* kUsage =
    "Usage: datafill_import --in PATH --out DIR [options]\n"
    "Converts C3D recordings to CSV, in millimetres and Y up. Never replaces a file.\n"
    "  --in PATH   a .c3d file, or a folder to search for them\n"
    "  --out DIR   where to write the .csv files; subfolders of --in are kept, so give each\n"
    "              subject its own\n"
    "  --up AXIS   the files' upward axis: x, y, z, -x, -y or -z (default: what each file\n"
    "              records; a file that records none is an error)\n";

bool isC3d(const std::filesystem::path& path) {
    const std::string extension = path.extension().string();
    return extension == ".c3d" || extension == ".C3D";
}

int run(int argc, char** argv) {
    using namespace datafill;
    namespace fs = std::filesystem;
    std::string in, out;
    C3dOptions options;
    const bool proceed = parseOptions(argc, argv, kUsage, [&](const std::string& option, const char* value) {
        if (option == "--in") in = value;
        else if (option == "--out") out = value;
        else if (option == "--up") options.up = value;
        else return false;
        return true;
    });
    if (!proceed) return 0;
    if (in.empty() || out.empty()) throw std::invalid_argument("--in and --out are required");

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
    for (const fs::path& file : files) {
        fs::path target = fs::path(out) / (folder ? file.lexically_relative(in) : file.filename());
        target.replace_extension(".csv");
        try {
            if (fs::exists(target)) throw std::runtime_error(target.string() + " already exists");
            const C3dRecording recording = readC3d(file, options);
            const Sequence& s = recording.sequence;
            fs::create_directories(target.parent_path());
            writeCsv(s, target);
            const auto missing = std::count(s.validity().begin(), s.validity().end(), std::uint8_t{0});
            std::printf("%s: %zu frames, %zu markers, %g fps, %.2f%% missing\n", target.string().c_str(), s.frames(),
                        s.markers(), static_cast<double>(s.frameRate()),
                        100.0 * static_cast<double>(missing) / static_cast<double>(s.validity().size()));
            if (recording.likelyFilled > 0) {
                std::printf("  note: %zu points are marked as interpolated or computed, so gaps were probably filled already\n",
                            recording.likelyFilled);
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
