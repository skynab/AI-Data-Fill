# Plan: filling missing 3D marker data

Status: phases 1 to 3 and the phase 5 model are done on synthetic data. Phase 4 has been [rehearsed on public recordings](#rehearsal-on-public-data) and needs the dataset. The dataset is expected in a few weeks (as of 2026-12-22).

## Problem

Each sequence has `L` frames of `N` 3D points, with `N` fixed. Points sometimes go missing for runs of 1 to `M` frames, where `M` is much smaller than `L` but may be a few hundred. We want to fill the missing points and leave every measured point unchanged.

We will have many clean sequences. Training examples come from hiding points in them:

| Field | Shape | Type |
|---|---|---|
| `points` | `(T, N, 3)` | float32 |
| `valid` | `(T, N)` | bool |

`T` is the training window length.

## Requirements

- Measured points come out bit-for-bit identical to the input.
- Hidden ground-truth values never reach the model or the normalisation step.
- Any model must beat the simple baselines, reported by gap length.

## C++ approach

The project is C++ throughout: data handling, baselines, evaluation, training and inference.

- **Build:** C++20 with CMake.
- **Core library:** no ML dependency, so it can be built and tested before choosing a model.
- **Model:** LibTorch, PyTorch's C++ library, for both training and inference. It should be an optional build target.
- **Baseline maths:** Eigen, for the PCA and rigid-body fits.
- **Tests:** GoogleTest.

**Where C++ helps.** It should pay off in loading, masking, baselines and deployed inference. Neural network training time is mostly spent in the same GPU kernels whether called from C++ or Python, so expect little training speedup. If C++ slows down model experiments, the fallback is to train in PyTorch, export the model (e.g. to ONNX), and keep everything else in C++. Phase 3 stayed in C++; revisit for the full model in phase 5.

**Training hardware.** The current development machine is an Apple Silicon Mac. It suits phases 1 and 2 and small models; full training may need an NVIDIA GPU machine.

### Components

| Component | Responsibility |
|---|---|
| Sequence | Contiguous `points` and `valid` storage, plus frame rate and marker names |
| Reader | Interface for loading sequences, with one implementation per source |
| Synthetic source | Generates test motion until the dataset arrives |
| Masker | Hides points with realistic, seeded, reproducible gaps |
| Filler | Common interface for every method, baseline or model |
| Evaluator | Scores any filler on identical masked data |
| Trainer | Model, losses, checkpoints |
| Marker list | Picks, orders and renames markers, so recordings that differ can form one dataset |
| Command-line tools | Fill a file, run an evaluation, train |
| Viewer | Shows raw and filled markers in 3D for checking by eye; see [VIEWER.md](VIEWER.md) |

The reader interface keeps the unknown dataset format out of the rest of the code.

## Phases

### Phase 1: Foundations on synthetic data (done)

- Build the sequence type, synthetic source, masker and evaluator.
- Synthetic motion: markers on a jointed skeleton with smooth joint motion, small sensor noise, and slight marker movement relative to the bones.
- Gap types: single markers, several markers together, whole frames, and gaps touching the window edge.

**Done when:** the evaluator runs end to end with a trivial filler, and tests show that measured points are unchanged and hidden values do not leak.

### Phase 2: Baselines on synthetic data (done)

1. Linear interpolation.
2. Cubic interpolation.
3. Rigid-body fill from neighbouring visible markers.
4. PCA / low-rank reconstruction.

**Done when:** there is a table of error by gap length for all four. Synthetic results check the code and give a rough picture only; they do not predict real accuracy.

**Result.** Mean position error in mm on synthetic data (`datafill_eval` defaults, seed 1):

| Gap length | Linear | Cubic | Rigid | PCA | Combined |
|---|---|---|---|---|---|
| 1 frame | 0.77 | 0.67 | 0.51 | 0.80 | 0.43 |
| 2-5 frames | 2.78 | 1.76 | 1.46 | 1.99 | 0.75 |
| 6-15 frames | 9.03 | 3.23 | 5.25 | 7.39 | 1.53 |
| 16-30 frames | 32.47 | 12.20 | 19.37 | 24.37 | 6.56 |
| 31-60 frames | 93.09 | 47.41 | 50.29 | 63.60 | 28.92 |

- **Combined is the bar for a model.** It uses rigid when at least two trusted helper markers stay visible for the whole gap, or when the gap touches an end, and cubic otherwise. It had the lowest error at every gap length on seeds 1 to 3.
- **Its weak spots:** gaps touching an end (50 mm), and gaps with few markers missing, where plain rigid is still better (3.9 mm against 5.2 mm with one missing).
- **Cubic is flattered by this data,** whose motion is a sum of slow sine waves. Combined relies on cubic, so it is flattered too. PCA is probably handicapped, because the synthetic joints move independently of each other. Expect the ranking to change on real captures.
- **Settings need retuning on real captures.** The PCA defaults were tuned on synthetic data. The combined rule was hardly sensitive to its settings there.

### Phase 3: First model on synthetic data (done)

- A small temporal convolutional network or transformer.
- It predicts a correction to a baseline fill (first linear, now combined).
- Measured points are copied through; predictions are used only where `valid` is false.

**Done when:** it can overfit a handful of sequences, then beats linear interpolation on held-out synthetic data. The combined baseline is the bar from phase 4 on. This proves the training pipeline, not the method.

**Result.** A temporal convolutional network (2.3 million weights), trained on 400 synthetic bodies. It was trained twice with the same settings, correcting a different starting fill each time. Mean position error in mm on bodies it never saw (`datafill_eval`, seed 1):

| Gap length | Linear | Cubic | Combined | Model from linear | Model from combined |
|---|---|---|---|---|---|
| 1 frame | 0.77 | 0.67 | 0.43 | 1.12 | 0.43 |
| 2-5 frames | 2.78 | 1.76 | 0.75 | 2.26 | 0.75 |
| 6-15 frames | 9.03 | 3.23 | 1.53 | 3.77 | 1.52 |
| 16-30 frames | 32.47 | 12.20 | 6.56 | 12.39 | 6.00 |
| 31-60 frames | 93.09 | 47.41 | 28.92 | 35.28 | 23.79 |
| All gaps, seed 1 | 53.70 | 25.94 | 15.48 | 20.53 | 12.96 |
| All gaps, seed 2 | 55.71 | 25.86 | 14.99 | 21.36 | 12.42 |
| All gaps, seed 3 | 48.44 | 20.66 | 12.17 | 17.71 | 9.99 |

- **The pipeline works.** The model from linear memorises a fixed batch of windows from four sequences (43 mm down to 1.5 mm) and cuts linear's overall error by about 60% on unseen bodies.
- **Starting from combined beats every baseline overall,** by 16-18% over combined on seeds 1 to 3. This is now the default (`datafill_train --base`).
- **The gain is all in gaps over 15 frames.** Up to 15 frames the model matches combined, so the baseline alone is enough there.
- **Two weak spots remain.** Gaps touching a recording's start or end do not improve (48.85 mm against 49.54 on seed 1, slightly worse on seed 2). With a single marker missing, plain rigid is still better than both (about 4 mm against 5-8).
- **Training stays in C++.** LibTorch on the Mac's GPU takes 0.10-0.15 s per step, which is fast enough for models of this size.
- **Inputs differ from the first plan.** Positions are relative to the body centre in each frame, not to one origin per window, so the network can run on a whole recording at once. Frame-to-frame movement is a separate input; without it, learning was very slow.

### Phase 3b: Long gaps (goal not met on synthetic data)

The problem is optical motion capture gap filling, with gaps of a few to a few hundred frames. Phases 1 to 3 and 5 were built and tested for up to 60.

Done so far:

- Two new methods. `neighbour` follows the markers that keep a steady distance; it adapts the idea of distance-weighted PCA (see [Prior work](#prior-work)) rather than copying it. `blended` averages methods by their measured error. `combined` is unchanged, so the older models still match their results.
- Attention trained from `blended` on gaps up to 300 frames, with a 512-frame window, 6 windows per step and 6000 steps. This was done twice: before and after the jump fix below.

Mean position error in mm on seeds 1 / 2 / 3 with gaps up to 300 frames (`datafill_eval --max-gap 300 --frames 2000 --sequences 10`). "Short" is the phase 5 model, trained on gaps up to 60. "First long" was trained and scored with the old `blended`, which the code no longer contains; "retrained" uses the current one:

| Gap length | Combined | Neighbour | Blended | Short | First long | Retrained |
|---|---|---|---|---|---|---|
| 1 frame | 1.05 / 0.35 / 0.46 | 1.04 / 0.54 / 0.84 | 0.83 / 0.37 / 0.48 | 0.87 / 0.31 / 0.42 | 1.06 / 0.42 / 0.81 | 0.83 / 0.37 / 0.48 |
| 2-5 frames | 1.16 / 2.44 / 0.34 | 1.27 / 2.36 / 0.72 | 0.96 / 2.10 / 0.51 | 0.85 / 1.10 / 0.32 | 1.13 / 4.60 / 0.58 | 0.95 / 2.09 / 0.51 |
| 6-15 frames | 1.71 / 2.34 / 3.26 | 4.50 / 5.86 / 4.94 | 1.73 / 2.20 / 2.30 | 0.71 / 1.04 / 0.94 | 1.30 / 1.85 / 2.57 | 1.72 / 2.15 / 2.30 |
| 16-30 frames | 3.48 / 2.67 / 5.09 | 19.89 / 15.44 / 10.15 | 3.21 / 2.51 / 4.87 | 0.83 / 1.00 / 1.63 | 1.95 / 1.90 / 3.68 | 2.93 / 2.24 / 4.87 |
| 31-60 frames | 30.10 / 21.46 / 15.66 | 52.18 / 49.32 / 35.94 | 21.39 / 19.37 / 13.94 | 12.05 / 6.44 / 3.48 | 11.34 / 10.30 / 7.06 | 17.62 / 15.98 / 10.92 |
| 61-120 frames | 90.68 / 83.81 / 76.21 | 93.60 / 29.00 / 99.38 | 70.37 / 27.72 / 69.96 | 53.73 / 54.24 / 42.19 | 35.06 / 26.76 / 35.52 | 43.82 / 27.63 / 46.99 |
| 121+ frames | 198.63 / 193.47 / 178.29 | 126.91 / 80.97 / 49.18 | 108.46 / 72.88 / 43.89 | 170.46 / 163.53 / 157.37 | 77.84 / 57.10 / 41.09 | 77.57 / 61.28 / 39.93 |
| All gaps | 131.79 / 136.85 / 117.63 | 97.95 / 62.66 / 61.14 | 77.75 / 52.63 / 46.57 | 105.47 / 112.16 / 94.60 | 51.54 / 41.28 / 33.35 | 54.33 / 44.75 / 36.86 |
| Jumps over 20 mm | 259 / 120 / 102 | 70 / 61 / 71 | 11 / 32 / 18 | 2096 / 2362 / 1080 | 494 / 367 / 264 | 102 / 31 / 45 |

With gaps up to 60 frames (the default evaluation), all gaps together:

| | Combined | Neighbour | Blended | Short | First long | Retrained |
|---|---|---|---|---|---|---|
| Mean error, mm | 15.48 / 14.99 / 12.17 | 25.55 / 23.68 / 17.21 | 11.70 / 10.23 / 8.15 | 5.35 / 5.37 / 3.80 | 7.51 / 7.58 / 5.68 | 10.82 / 9.28 / 7.69 |
| Jumps over 20 mm | 397 / 339 / 190 | 114 / 103 / 95 | 34 / 23 / 16 | 276 / 262 / 99 | 336 / 508 / 192 | 44 / 29 / 21 |

- **The retrained model only helps when 17 or more markers are missing at once** (up to 300 frames: 123.41 / 96.91 / 85.73 down to 80.58 / 78.25 / 62.49). With fewer missing it leaves `blended` almost unchanged. Total dropouts are also where synthetic motion flatters a model most (see phase 5), so expect little of this gain on real data.
- **It learned less than the first long model:** 52 mm against 45 on the same validation recordings, with the same settings. There is one run of each, so this could be chance rather than the new starting fill.
- **No single model is best at every length.** Short leads from 2 to 30 frames but fails beyond 120 and jumps far more than `blended`.
- **For now, use `blended` for long gaps.** Train again on real recordings before tuning further on synthetic ones.

**Jumps, fixed in `neighbour` and `blended`.** Both could move a marker hundreds of millimetres in one frame, mid-gap. The viewer showed it; mean error hid it. `datafill_eval` now counts jumps: frames where the error's step changes by more than 20 mm. `blended` before and after, on seeds 1 / 2 / 3, which were not used for tuning:

| | Jumps before | Jumps after | Worst before, mm | Worst after, mm | Mean before, mm | Mean after, mm |
|---|---|---|---|---|---|---|
| Gaps up to 60 | 855 / 1292 / 838 | 34 / 23 / 16 | 607 / 743 / 260 | 59 / 32 / 40 | 12.62 / 11.13 / 8.21 | 11.70 / 10.23 / 8.15 |
| Gaps up to 300 | 917 / 1154 / 924 | 11 / 32 / 18 | 852 / 2471 / 2402 | 40 / 177 / 31 | 89.39 / 63.40 / 54.36 | 77.75 / 52.63 / 46.57 |

There were three causes:

- **Helpers changing.** Each set of helpers has its own offset, so switching sets moved the marker. The fill now steps from frame to frame using only helpers visible in both, and solves the whole gap at once from both ends.
- **The body's facing flipping.** All markers counted the same when fitting the body, so swinging arms blurred the average pose until the way it faced could spin round in one frame. Markers now count by how well they keep their place, so the trunk decides.
- **Weights changing in steps** when averaging methods in `blended`. They now change smoothly.

What is left is mostly corners at total dropouts, as linear interpolation has. The 177 mm case happens when the helpers lie almost in a line, which leaves their twist undetermined. `rigid` and `pca` still jump, and `combined` can where it uses them. They stay as they are, as plain reference methods. Models trained from `blended` before this change no longer match it, so do not use them with the current code.

**Done when:** the best model beats every baseline in every gap-length row up to 300 frames, on seeds 1 to 3. **Not met:** the retrained model ties or narrowly loses in some rows up to 30 frames, such as 2-5 frames on seed 3 (0.51 against 0.34 for combined).

### Phase 4: Real data

- Convert the actual format to the project's CSV format (`datafill_import` does this for C3D), then inspect the data with `datafill_data` before training.
- Measure `N`, frame rate, noise and, if raw captures are available, real gap statistics. `datafill_data` reports the gaps, and `--gaps-from` copies them into training and evaluation.
- Check whether the "clean" data was itself gap-filled. Points that C3D files mark as interpolated are already left out of training and evaluation. Fills that are not marked still have to be found some other way.
- Split by subject, never by window. `datafill_data` does this if each subject has its own folder.
- Rerun all baselines, then train the convolution and attention models.

**Done when:** baselines and model are compared on held-out real recordings.

### Phase 5: Full model (done on synthetic data)

- One token per marker per 4 frames, with a correction for every frame. One token per frame needs about 12 GB to train on 16 windows of 192 frames.
- Alternate **temporal attention** (each marker across time) with **spatial attention** (markers within a frame). This avoids the cost of full attention over `T × N` tokens.
- Relative or rotary time encoding, plus a learned marker-identity embedding.
- Missing markers use a learned mask token, with `valid` as an input feature. They are not masked out of the attention keys: that would stop missing markers sharing information, and gives NaN when every key in a row is masked.

**Done when:** it beats the phase 3 model and the best baseline on the gap lengths that matter.

**Result.** 0.8 million weights, trained with `--architecture attention` for 57 minutes on the same synthetic bodies as phase 3. It saw half as many windows (16 per step, not 32). Mean position error in mm on bodies it never saw:

| Gap length | Combined | Convolution | Attention |
|---|---|---|---|
| 1 frame | 0.43 | 0.43 | 0.41 |
| 2-5 frames | 0.75 | 0.75 | 0.61 |
| 6-15 frames | 1.53 | 1.52 | 0.82 |
| 16-30 frames | 6.56 | 6.00 | 1.94 |
| 31-60 frames | 28.92 | 23.79 | 10.01 |
| All gaps, seed 1 | 15.48 | 12.96 | 5.35 |
| All gaps, seed 2 | 14.99 | 12.42 | 5.37 |
| All gaps, seed 3 | 12.17 | 9.99 | 3.80 |

- **Do not expect this margin on real data.** Synthetic motion is a sum of a few sine waves, and the model has learned that. With every marker missing for 45 frames it is only 4.3 mm off (cubic: 22.2), which nothing in the recording could justify for real movement.
- **The fairer sign is gaps where other markers stay visible.** With 4 markers missing for 45 frames: 2.4 mm, against 5.1 for combined and 5.8 for convolution.
- **There is no leak.** Those two checks used files with the hidden values deleted, scored outside the project's evaluator.
- **Gaps at a recording's start or end remain the weak spot** (20-34 mm), though better than combined (32-50 mm).
- **Validation error was still falling at the end,** so longer training may help. That is not worth tuning on synthetic data.
- **It is slower:** about 0.17 ms per frame to fill, against 0.02 for combined.

### Phase 6: Deployment

- Fill long sequences with overlapping windows, blending the predictions. Done with the attention model.
- Use interpolation for very short gaps if evaluation shows it is as good as the model.
- Profile, then optimise what the profile shows.

### Later, if needed

Diffusion or another generative model, only if long gaps come out visibly over-smoothed.

## Training details

- **Window length:** start with `T` at 2–4 × `M`, so gaps have context on both sides.
- **Masking:** hide contiguous runs of 1 to `M` frames, not independent random frames.
- **Normalisation:** subtract each frame's body centre, computed from valid and interpolated points only.
- **Augmentation:** random rotation about the vertical axis.
- **Loss:** L1 or Huber on hidden points, plus velocity or acceleration terms on the final merged sequence to penalise jumps at gap edges. Consider a distance-preservation term for markers on the same rigid segment.

## Evaluation

Report each of these by gap length and by number of markers missing at once:

- Position error in millimetres: mean, median and 95th percentile.
- Velocity and acceleration error.
- Size of the jump at gap edges.
- Change in distance between markers on the same rigid segment.
- Runtime per frame.

Use a fixed, seeded set of masks so methods are compared on the same gaps.

## Prior work

| Source | What it found | What it means here |
|---|---|---|
| [Kucherenko et al. 2018](https://arxiv.org/abs/1803.02665), neural networks on CMU data | Linear interpolation beat every other method, including theirs, on gaps of about 10 frames. The networks held up on gaps of seconds. They do not use frames after the gap | Always compare short gaps with interpolation. Long gaps are where a model earns its place. We use both sides of the gap |
| [Holden 2018](https://theorangeduck.com/page/robust-solving-optical-motion-capture-data-denoising), markers to skeleton | Works on one frame at a time, in a frame fitted to torso markers, then smooths. Trained by hiding markers and by moving some up to tens of centimetres, which also covers mislabelled markers. Its author could not get networks that use time to match it | A different task: it outputs joints and needs skeleton data. Worth borrowing: a torso-aligned frame, and training with displaced markers if real data has mislabels |
| [Gløersen and Federolf 2016](https://doi.org/10.1371/journal.pone.0152616), PCA on gait data | Weights markers by closeness to the missing one (Gaussian, 200 mm) and fills each marker separately. Median errors of 2-5 mm on real movement with gaps of 20-480 frames, against 12-116 mm for splines | On real movement PCA can be far better than our synthetic ranking suggests. `weighted` now follows this method; see [below](#while-waiting-for-the-dataset) |
| [Kucherenko et al. 2024](https://arxiv.org/abs/2410.14334), choosing metrics | Animators' ratings followed velocity error closely and position error only weakly. In their data, gaps averaged 1 second and a quarter of the markers | Do not rank methods on position error alone; the evaluator already reports velocity and segment length. Test gaps of about 120 frames with many markers missing |

These results come from other datasets and protocols, so their numbers cannot be compared directly with ours.

## Open questions

| Question | Affects |
|---|---|
| What are `N`, `M` and the frame rate? `M` is probably a few hundred frames | Window length, attention cost |
| What is the file format (C3D, CSV, other)? | Reader |
| Is marker *i* the same body location in every sequence? | Identity embedding. If not, the model must not depend on marker order |
| Offline or real-time? | Real-time cannot see past the gap, which changes the model and the baselines. This plan assumes offline |
| Bodies, props or both? | Synthetic data, rigid-body baseline, losses. This plan assumes bodies |
| Does the data contain mislabelled or swapped markers? | Whether the model must also distrust measured points, which this plan never changes |
| Are raw captures with real gaps available? | Realistic masking |
| What are the target platform and speed? | Deployment choices |

## While waiting for the dataset

Phases 1 to 3 and the phase 5 model are complete, and so is the infrastructure for phase 4: a CSV recording format, dataset checks and summary, saved splits by subject, a tool that fills one file, and training and evaluation on files. It has been run on synthetic and [public](#rehearsal-on-public-data) recordings.

C3D import is also done. It reads 45 of 46 [sample files from c3d.org](https://www.c3d.org/sampledata.html) (sets 00, 01, 02, 03, 08, 26 and 29), from seven or more makers' systems; the other has no markers. Files holding the same recording in all six number formats give the same positions, to within the rounding of the whole-number formats. What those files say about real data:

- **Most do not record which axis is up,** and they do not all agree, so it has to be given.
- **Marker lists differ between recordings, even within one set.** Some have unnamed tracks or virtual markers. `datafill_import --markers` picks, orders and renames them.
- **Several mark some points as interpolated.** The import records which, and datasets load them as missing. Checked only on generated files: scores and training were the same whether those points held wildly wrong positions or were missing.

A first look at real motion: one OptiTrack recording from set 29 (79 seconds, 34 markers, 100 fps), mean position error in mm, evaluation seed 1. One recording settles nothing.

| | Linear | Cubic | Rigid | PCA | Combined | Neighbour | Blended |
|---|---|---|---|---|---|---|---|
| Gaps up to 60 | 40.36 | 18.68 | 26.20 | 27.91 | 17.33 | 22.40 | 12.97 |
| Gaps up to 300 | 143.06 | 175.71 | 98.39 | 103.73 | 163.20 | 86.90 | 81.77 |
| Up to 60, touching an end | 7.59 | 7.59 | 6.14 | 4.79 | 6.14 | 20.82 | 20.47 |

`blended` is best overall here too. These scores are from after a fix that this recording led to. In recordings over about 3,800 frames, `neighbour` could not measure how quickly a marker returns to its usual place on the body, and used a fixed guess that was much too fast. On gaps touching an end, `neighbour` was 70.73 mm off and `blended` 53.79. Our synthetic recordings were too short to show it, so also test on long ones.

Both are still worse than holding still on gaps touching an end here, because the person hardly moves at either end, while the methods expect the recording's average movement. Do not tune for that on one recording.

**Distance-weighted PCA** (`weighted`) is done, as a fairer stand-in for Gløersen and Federolf than `pca`. It was written from the paper, not checked against the authors' code. Mean position error in mm on synthetic seeds 1 / 2 / 3:

| | PCA | Weighted |
|---|---|---|
| Up to 60, all gaps | 37.52 / 39.39 / 31.13 | 37.20 / 41.92 / 31.29 |
| Up to 60, 1 marker missing | 20.99 / 21.13 / 19.84 | 8.93 / 17.38 / 8.82 |
| Up to 60, 2-4 missing | 21.39 / 27.18 / 19.77 | 15.98 / 24.50 / 15.88 |
| Up to 300, all gaps | 122.29 / 93.37 / 89.30 | 133.84 / 123.40 / 106.89 |

- It helps when few markers are missing, but is no better overall, and is worse on long gaps. `blended` is far ahead of both.
- This is not the paper's setting. There, few markers had gaps; here nearly all do, which takes away its training frames and helpers. Judge it on real recordings.
- One setting was changed from the paper's default after a test on seed 11: how close a helper with gaps of its own must be (1, not 0.5).

**Copying real gaps** (`--gaps-from`) is done. Tried only on generated recordings, where the right markers went missing together for the right lengths.

### Rehearsal on public data

Phase 4 was rehearsed on [recordings of children and adolescents](https://zenodo.org/records/20504820) (CC BY 4.0): 43 people, 4604 files, 474 minutes at 90 fps, 53 markers, many tasks. They are in `data/susu`, which is git-ignored. `datafill_data` split them by person: 35 for training, 4 for validation, 4 for test. The test people have not been used.

**The data.** Only 0.13% of points are missing, and no file marks points as filled, so it says little about real gaps. A sample of 60 recordings had no stretch smooth enough to be linear or cubic interpolation; fills made in other ways would not show. Recordings are short: half are under 501 frames, and 47 to 3352 in all.

The validation scores below, and those for bone repair, are on recordings with the reported swaps undone: see "Swapped markers". The model scored below was trained with swaps still in its data. Training it again without them made no difference.

**Baselines** on the validation people, mean position error in mm, seed 1:

| | Hold | Linear | Cubic | Rigid | PCA | Weighted | Combined | Neighbour | Blended |
|---|---|---|---|---|---|---|---|---|---|
| 1 frame | 4.06 | 0.61 | 0.63 | 0.50 | 0.48 | 0.55 | 0.48 | 0.59 | 0.44 |
| 2-5 frames | 9.17 | 1.18 | 1.04 | 0.88 | 0.94 | 0.96 | 0.74 | 0.95 | 0.69 |
| 6-15 frames | 24.29 | 4.18 | 2.51 | 2.75 | 3.48 | 3.00 | 1.53 | 2.67 | 1.53 |
| 16-30 frames | 50.98 | 15.03 | 8.71 | 9.26 | 11.80 | 10.30 | 5.16 | 8.49 | 4.76 |
| 31-60 frames | 95.64 | 34.19 | 20.10 | 18.16 | 24.04 | 22.80 | 11.98 | 15.01 | 9.24 |
| All, gaps up to 60 | 63.65 | 20.92 | 12.30 | 11.57 | 15.15 | 14.08 | 7.34 | 9.88 | 5.94 |
| Touching an end | 71.24 | 71.24 | 71.24 | 20.56 | 32.07 | 32.88 | 20.56 | 12.14 | 11.85 |
| All, gaps up to 300 | 174.95 | 80.16 | 81.62 | 42.92 | 45.94 | 54.30 | 54.69 | 34.21 | 31.41 |

- **`blended` is best overall at both limits.** On gaps up to 300, `neighbour` is slightly ahead with 1 to 8 markers missing, and at an end.
- **`weighted` beats `pca` on gaps up to 60 but not up to 300,** and is well behind `blended` on both. Its weak showing on synthetic data was not only down to the data.
- **Synthetic data was too hard,** not too easy, for most methods: the errors here are about half as large.

**Model.** Attention, correcting `blended`, on 35 people, gaps up to 60 frames, 192-frame window, 6000 steps (`models/susu-attention.pt`, not in git). It skipped 481 recordings shorter than the window. The same gaps for both, mean position error in mm on the validation people:

| | Blended | Model |
|---|---|---|
| 1 frame | 0.44 | 0.44 |
| 2-5 frames | 0.69 | 0.67 |
| 6-15 frames | 1.53 | 1.37 |
| 16-30 frames | 4.76 | 4.15 |
| 31-60 frames | 9.24 | 8.13 |
| 1 marker missing | 1.37 | 1.44 |
| 2-4 missing | 2.03 | 2.09 |
| 5-8 missing | 4.59 | 4.51 |
| 9-16 missing | 5.39 | 5.25 |
| 17+ missing | 7.71 | 6.35 |
| All, seed 1 | 5.94 | 5.23 |
| All, seed 2 | 5.54 | 4.93 |
| Jumps over 20 mm, seeds 1 / 2 | 1876 / 1839 | 1907 / 1928 |
| All, gaps up to 300, seed 1 | 31.41 | 30.65 |
| Jumps, gaps up to 300, seed 1 | 3067 | 4990 |

- **The model is 11-12% better than `blended`, not the 60% or more it managed over `combined` on synthetic data.** As expected, most of that margin was the synthetic motion.
- **Nearly all of the gain is when 17 or more markers are missing at once.** With 1 to 4 missing it is slightly worse. Whether it is worth using depends on how often that many vanish in real captures, which this dataset cannot say.
- **On its own it is a poor choice for gaps longer than it was trained on:** hardly more accurate, and many more jumps.
- **The model is now left out where it does not help.** A gap with fewer than 5 markers missing on average gets plain `blended`. The gain is tiny, because the model was only slightly worse there. The 5 was chosen on gap seeds 3 and 4, then scored on seeds 1 and 2, all on the same four people. Any limit from 5 to 17 gave almost the same total. Check it again on the real data.

| Mean mm, seeds 1 / 2 | Model everywhere | With the switch |
|---|---|---|
| 1 marker missing | 1.44 / 1.49 | 1.40 / 1.45 |
| 2-4 missing | 2.09 / 1.92 | 2.06 / 1.90 |
| All | 5.23 / 4.93 | 5.23 / 4.93 |

- **Gaps longer than the model was trained on now get `blended` too.** That is where nearly all the extra jumps were: inside gaps over 60 frames, not at their edges. It gives up about 60% of the model's small gain on long gaps. Shorter gaps are not affected. The fix that keeps the gain is to train on longer gaps. With gaps up to 300 frames, seeds 1 / 2:

| | Blended | Model, any length | Model up to 60 frames |
|---|---|---|---|
| Mean mm | 31.41 / 43.67 | 30.65 / 42.86 | 31.10 / 43.37 |
| Jumps over 20 mm | 3067 / 2639 | 4995 / 3877 | 3143 / 2631 |

  All with the 5-marker limit. Model files now record the longest gap they were trained on. `models/susu-attention.pt` is older, so it needs `--model-up-to 60`.
- Validation error was still falling slowly (5.50, 4.98, 4.87 mm at 2000, 4000 and 6000 steps). It was one training run, and four people to score on.

**Problems it found in our tools, all fixed:**

- Some files hold two sets of markers, one of them empty, and which one changes between files. The marker list could pick the empty one. Subjects that were never measured are now left out, and the name with the most points wins.
- The drafted marker list included 66 markers that never had a position.
- A note wrongly said markers may be computed when the rest were just empty.
- Training picked short and long recordings equally often. Now every window is equally likely.

### Use in Motive

The goal is a gap-filling feature in Motive. `blended` comes first: it needs no training, works with any marker set and has no LibTorch dependency. `fillGaps` in `engine.hpp` is the interface for it, with progress, cancelling, a gap length limit, a choice of markers, and the suspicious-gap checks. Not done:

- Building on Windows or Linux. Only macOS has been tried.
- A comparison with Motive's own methods on real takes.
- A C interface. It is needed only if Motive must load this as a library built with another compiler.

### Swapped markers

`findSwaps` (`swaps.hpp`) looks at each pair of markers whose paths would carry on better if exchanged, and finds the most likely stretches with a two-state Viterbi search. The evidence is how smoothly both paths run and whether the markers keep their usual distances to others. Settings were chosen on four training people.

**Swaps put into the recordings of the four validation people,** two markers within 250 mm of each other, 90 fps:

| Swap lasts | Found, in plain sight | Found, both unseen for 15 frames before and after |
|---|---|---|
| 3 frames | 90.5% | 0% |
| 15 frames | 93.4% | 84.3% |
| 60 frames | 99.7% | 99.5% |
| 200 frames | 100% | 100% |

Nearly all found were right to the frame. There were 6 wrong reports in 2900 trials.

**The public dataset has real swaps in it.** Before any were put in, 51 were reported in 23 of the 432 validation recordings, and 169 in 60 of 432 from the four training people. In 42 of the 51 the positions leave no doubt: both markers exchange places in one frame. The other 9 are a mix of shuffles of three or more markers and doubtful cases.

- So about 1 in 10 recordings had wrong data in our rehearsal, both in training and in scoring. The validation scores were then rerun with all 51 undone, including the 9 doubtful ones, and the same gap seeds. Hardly anything changed, and no conclusion did:

| Mean mm, seeds 1 / 2 | Swaps left in | Swaps undone |
|---|---|---|
| Blended, gaps up to 60 | 5.96 / 5.58 | 5.94 / 5.54 |
| Model with the switch, gaps up to 60 | 5.23 / 4.96 | 5.23 / 4.93 |
| Blended, gaps up to 300 | 31.47 / 43.73 | 31.41 / 43.67 |
| Bone repair, whole chain, 120 frames | 15.92 / 15.80 | 15.66 / 15.52 |

- **Retraining without the swaps made no difference.** 1233 reported swaps were undone in 476 of the 3741 training recordings, without checking each one. The model was then trained again with the same settings and seed (`models/susu-attention-fixed.pt`, not in git). Both models everywhere, on the same gaps up to 60 frames, in the corrected validation recordings:

| Gap seed | 1 | 2 | 3 | 4 | Mean |
|---|---|---|---|---|---|
| Trained with swaps, mm | 5.23 | 4.93 | 5.23 | 4.98 | 5.09 |
| Trained without, mm | 5.26 | 4.91 | 5.22 | 5.03 | 5.11 |
| Trained with swaps, jumps over 20 mm | 1907 | 1928 | 1776 | 1605 | 1804 |
| Trained without, jumps over 20 mm | 1828 | 1839 | 1902 | 1522 | 1773 |

- It is one training run each, so this cannot rule out a small effect either way. On gaps up to 300 frames, with the 5-marker and 60-frame limits, the two also match: 31.10 / 43.37 mm against 31.13 / 43.41.
- Training took 95 minutes with the Mac kept awake. The first run's 10 hours seem to have been mostly sleep.
- The 5-marker limit and the bone repair settings were chosen with swaps left in, and were not chosen again.
- **Run it on the real data first,** before training.
- A 10-minute take with 10% missing takes 16 s, and under 1 s with none missing.
- Not done: swaps that last a whole recording (needs a template of the marker set), and one marker taking another's name while the other is lost for good.

### Bone repair (prototype)

Replaces the rotation of chosen bones over chosen frames (`bones.hpp`, `datafill_repair`). `learned` predicts the bad bones from the good ones with ridge regression on the same recording, then bridges what is left between the good frames either side. How much to learn, and how to bridge, is decided by trial repairs of good stretches of the recording.

Scored by replacing good motion with nonsense and repairing it. The motion is the public dataset, turned into 15 bones with `datafill_susu_bones`. Settings were chosen on four training people; this is the four validation people, 400 repairs per row, seeds 1 / 2. Mean position error in mm, 100 mm out from each bone affected, at 90 fps:

| | Slerp | Smooth | Learned |
|---|---|---|---|
| One bone, 15 frames | 4.71 / 5.74 | 3.73 / 4.01 | 3.38 / 3.82 |
| One bone, 30 frames | 13.27 / 10.23 | 8.02 / 7.05 | 8.54 / 6.83 |
| One bone, 60 frames | 18.48 / 20.00 | 14.55 / 15.75 | 13.10 / 13.74 |
| One bone, 120 frames | 23.08 / 22.15 | 23.23 / 24.31 | 10.74 / 11.00 |
| Whole chain, 15 frames | 5.66 / 5.46 | 3.82 / 3.79 | 3.72 / 3.94 |
| Whole chain, 30 frames | 12.11 / 13.52 | 7.59 / 8.93 | 8.39 / 9.73 |
| Whole chain, 60 frames | 29.92 / 23.98 | 22.28 / 17.85 | 20.41 / 16.32 |
| Whole chain, 120 frames | 30.81 / 30.95 | 31.59 / 28.48 | 15.66 / 15.52 |

- **Learning pays off from about 60 frames, and halves the error at 120.** Up to 30 frames it is no better than `smooth` on position, and about 10% worse for a whole chain at 30, though its angles are closer in every row.
- **Standing in markers for bones and using `blended` was tried first and dropped.** It did not clearly beat `smooth`, and jumped more.
- **The root is only interpolated:** 21 mm off at 60 frames and 41 to 47 at 120.
- The bones come from a rough solve of our own, so noise and shoulder movement differ from Motive's. Recordings are short and often repeat one movement, which suits learning. Check on real takes.
- Not done: finding bad stretches, keeping feet planted, limiting joints to what a body can do, and reading FBX.

When requesting the data, ask for a small sample file early, the answers to the questions above, and whether any gaps were already filled.
