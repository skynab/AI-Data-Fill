# AI-Data-Fill
A toy repository for trying to convert clean marker based motion capture data files into training data for an AI data filling method.

See [PLAN.md](PLAN.md) for the approach and current status.

## Build and test

Needs CMake 3.20+, a C++20 compiler, Eigen and GoogleTest (`brew install eigen googletest`).

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build -j4
```

Add `-DDATAFILL_SANITIZE=ON` for address and undefined-behaviour checks, or `-DDATAFILL_BUILD_TESTS=OFF` to build without GoogleTest.

## Compare methods

```bash
./build/datafill_eval --max-gap 60 --fraction 0.1
```

This generates synthetic motion, hides points, fills them with every method and prints the errors side by side: by gap length, by markers missing at once, and by whether the gap touches the start or end. Add `--method rigid` to see all the metrics for one method.

| Method | How it fills a gap |
|---|---|
| `hold` | Repeats the last measured position (reference only) |
| `linear` | Straight line across the gap |
| `cubic` | Natural cubic spline through the measured points |
| `rigid` | Moves with the visible markers that stay at a constant distance |
| `pca` | Low-rank reconstruction fitted to the recording |
| `weighted` | PCA with nearby markers counting most, one gap at a time, after Gløersen and Federolf (2016) |
| `combined` | `rigid` or `cubic`, chosen for each gap |
| `neighbour` | Learns from the recording where the marker sits relative to the markers that move with it |
| `blended` | Averages `linear`, `cubic` and `neighbour`, weighted by the error each is expected to have |

Synthetic scores check the code; they do not predict accuracy on real captures.

## Train the model

The model is optional and needs [LibTorch](https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.12.0.zip) unpacked at `third_party/libtorch` (tested with 2.12.0 on an Apple Silicon Mac). For a copy elsewhere, pass `-DCMAKE_PREFIX_PATH=/path/to/libtorch`.

```bash
cmake -S . -B build -DDATAFILL_BUILD_MODEL=ON
cmake --build build
./build/datafill_train --out models/first.pt
./build/datafill_eval --model models/first.pt
```

Training uses a GPU if there is one. The model learns a correction to the `combined` fill; `--base linear` starts from linear interpolation instead. The defaults take about 15 minutes on an M1 Pro. `--architecture attention` is far more accurate on synthetic data but takes about an hour and 2.5 GB of GPU memory. `--help` lists the options. A model that starts from `blended` leaves gaps longer than it was trained on to `blended`. With the default `combined`, use `--method blended` for gaps over 60 frames instead of the model: see phase 3b in [PLAN.md](PLAN.md).

## Use recordings from disk

A dataset is a folder of CSV recordings, with one subfolder per subject. The format is described in `include/datafill/csv.hpp`: millimetres, Y up, and empty cells for missing points. The `data/` folder is git-ignored.

C3D recordings can be converted. Put each subject in a folder of its own:

```bash
./build/datafill_import --in captures --out data
```

This converts to millimetres and Y up, and removes a subject prefix from marker names. Many files do not record which axis is up. Those are an error unless you give it, usually with `--up z`; check in the viewer that the body stands upright. `--up` applies to every file, even one that records something else.

If the recordings do not all have the same markers in the same order, make a marker list first:

```bash
./build/datafill_import --in captures --list-markers markers.txt
./build/datafill_import --in captures --out data --markers markers.txt
```

The first command writes every marker name it finds, with those missing from some recordings commented out. Edit the list to choose the markers and their order, and put any other names a marker goes by after it, such as `LASI, L_ASIS`. A recording that lacks a listed marker is skipped with an error; `--absent empty` keeps it, with that marker missing throughout.

Some files mark points as interpolated, which means gaps were filled before you got them. These points are kept in the CSV file, with `# filled` lines saying where they are. Datasets load them as missing, so they are never used as the truth in training or scoring. Not every program follows this convention: if the marks are wrong, delete those lines. `datafill_fill` ignores the marks and keeps the points as they are.

```bash
./build/datafill_data --dir data
./build/datafill_train --data data --out models/real.pt
./build/datafill_eval --data data --model models/real.pt
./build/datafill_fill --in gappy.csv --out filled.csv --model models/real.pt
```

- `datafill_data` checks every recording, prints a summary, and assigns each subject to training, validation or test in `data/splits.txt`. Subjects already assigned never move. Add `--synthetic 30` to fill a new folder with sample recordings.
- `datafill_eval` scores the validation split. Keep `--split test` for final results.
- `datafill_fill` uses the `blended` method if no model is given. It was the most accurate method without training on real recordings: see the rehearsal in [PLAN.md](PLAN.md).
- A model that starts from `blended` is used only in gaps with 5 or more markers missing on average, and no longer than the gaps it was trained on; the rest get `blended`. `--model-from N` and `--model-up-to N` change the limits; `--model-from 1 --model-up-to 0` uses the model everywhere. Model files made before 23 December 2026 do not say how long their training gaps were, so give `--model-up-to` with those. `datafill_eval` does the same.
- A model remembers its markers and frame rate, and refuses recordings that differ.

### Practise on realistic gaps

Made-up gaps may not look like yours. If you have raw recordings, from before any gap filling, with the same markers and frame rate, copy their gaps instead:

```bash
./build/datafill_data --dir raw
./build/datafill_eval --data data --gaps-from raw --max-gap 300
./build/datafill_train --data data --gaps-from raw --max-gap 300 --out models/real.pt
```

The first command shows how long gaps last, how many markers are missing at once, and which go missing most. The others hide the same markers together for the same lengths of time, up to `--max-gap`. `--fraction` still sets how much is hidden: if it is far above the real share, copied gaps pile up and more markers are missing at once than really are.

## Look at a fill in 3D

```bash
./build/datafill_view --raw gappy.csv --filled filled.csv --out check.html
```

This writes one web page that works in any browser and uses nothing from the network. Measured markers are white, filled ones green, and fills that look wrong orange. The list of gaps starts with the most suspicious and says why. Press `N` for the next gap, `S` to see raw and filled side by side, and space to play; the buttons' tooltips give the other keys. Drag to turn, shift-drag to move, and scroll to zoom. If you have the true positions, add `--truth clean.csv` to see the errors. No flag does not mean a fill is right: [VIEWER.md](VIEWER.md) says how much the checks catch. For a long recording, `--start` and `--frames` choose a part. The page contains the motion data, so share it as carefully as the recording.

## Find swapped markers

Finds stretches in which two markers carry each other's names, and can exchange them back:

```bash
./build/datafill_swaps --in data                                    # Checks every recording in a folder.
./build/datafill_swaps --in take.csv --out fixed.csv --view swaps.html
```

- **Check each one before trusting it.** Most reports in real recordings were clearly right, but not all.
- Do this before filling gaps or training: a swap is wrong data that looks measured.
- The names used for most of the recording are taken to be right. A swap that lasts all of it cannot be found, and one that lasts over half is reported the wrong way round.
- Swaps of a few frames are missed if the markers were out of sight on both sides of it.
- From C++, use `findSwaps` and `undoSwaps` in [`swaps.hpp`](include/datafill/swaps.hpp). `datafill_swap_eval` scores them on a dataset.

## Repair bone data

This is a prototype. It replaces a stretch of a skeleton's motion that you know is wrong, in a BVH file:

```bash
./build/datafill_repair --in take.bvh                      # Lists the bones.
./build/datafill_repair --in take.bvh --out fixed.bvh --chain LeftArm --from 400 --to 519 --view fixed.html
```

- `--chain` repairs a bone and every bone below it. `--bones` repairs only the ones named, and those below move with them. If markers were swapped, use `--chain`, because the bones below usually absorbed part of the error.
- Bone lengths, other bones and other frames never change.
- It learns from the rest of the recording how the bad bones turn with the good ones, so include some good motion of the same kind. The root (hips) is only interpolated.
- It does not find bad stretches, and does not stop feet from sliding.
- If markers were swapped and you still have them, it is better to fix the labels and solve again. That gives the real motion, not an estimate.
- `datafill_bone_eval --data DIR` scores the methods on a folder of good BVH files.

## Use it in another program

[`include/datafill/engine.hpp`](include/datafill/engine.hpp) is all a host program needs. It fills gaps with `blended` and says which fills look wrong. It needs only Eigen, not LibTorch.

```cmake
add_subdirectory(AI-Data-Fill)
target_link_libraries(your_program PRIVATE datafill)
```

```cpp
#include "datafill/engine.hpp"

datafill::Sequence take(frames, markers, frameRate);     // Every point starts out missing.
take.setPoint(frame, marker, {x, y, z});                 // For each measured point, in millimetres.

datafill::FillOptions options;
options.maxGap = 120;                                    // Frames; 0 for any length.
options.markers = {4, 5};                                // Leave empty for all.
options.progress = [&](double done) { return !userPressedCancel; };

const datafill::FillResult result = datafill::fillGaps(take, options);
for (const datafill::GapFill& fill : result.gaps) {
    if (fill.suspicious()) { /* fill.gap says where, fill.check.findings says why */ }
}
```

- Measured points are never changed. If it is cancelled, you get the recording back unfilled.
- `progress` is called on the thread doing the work, so run `fillGaps` off the interface's thread. Different threads can fill different recordings at once.
- Ten minutes at 100 fps with 45 markers takes about 7 seconds and 430 MB on an M1 Pro. Cancelling takes effect within about a quarter of a second.
- Pass all the markers even to fill one, because the others are what it is filled from.
- It is a static C++20 library, to be built with the same compiler and settings as the host. It has only been built on macOS so far.

## Add a method

Derive from `Filler` in `include/datafill/filler.hpp` and implement `predict()`. The base class keeps measured points unchanged and hides missing values from the method. To use a new file format, convert it to the CSV format with `writeCsv()`, as `tools/import.cpp` does for C3D.
