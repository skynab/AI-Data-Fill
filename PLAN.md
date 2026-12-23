# Plan: filling missing 3D marker data

Status: phases 1 to 3 and the phase 5 model are done on synthetic data; phase 4 needs the dataset. The dataset is expected in a few weeks (as of 2026-12-22).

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

### Phase 3b: Long gaps (next)

The problem is optical motion capture gap filling, with gaps of a few to a few hundred frames. Everything above was built and tested for up to 60. Mean position error in mm with gaps up to 300 frames (`datafill_eval --max-gap 300 --frames 2000 --sequences 10`, seed 1 only; both models were trained on gaps up to 60):

| Gap length | Cubic | Rigid | PCA | Combined | Convolution | Attention |
|---|---|---|---|---|---|---|
| 31-60 frames | 44.15 | 61.86 | 62.19 | 30.10 | 25.19 | 12.05 |
| 61-120 frames | 119.79 | 101.75 | 110.38 | 90.68 | 85.19 | 53.73 |
| 121+ frames | 290.48 | 138.81 | 162.05 | 198.63 | 196.51 | 170.46 |

- **Combined is the wrong bar for long gaps.** It falls back to cubic when helpers are not visible for the whole gap, and cubic drifts badly. With one marker missing it is 50.9 mm off; plain rigid is 7.3.
- **The models inherit that,** because they correct combined. Their 192-frame window is also shorter than the longest gaps, so a window can hold no measured point for a marker.

Steps:

1. Add distance-weighted PCA (see [Prior work](#prior-work)) as a baseline.
2. Fix how combined chooses on long gaps, using rigid or weighted PCA where helpers come and go. This changes the models' starting fill, so both must be retrained and the old model files stop matching their results.
3. Train attention on gaps up to 300 frames with a window longer than the gap. Check memory first: 192 frames already needs 2.5 GB at batch 16.

**Jumps, fixed in `neighbour` and `blended`.** Both could move a marker hundreds of millimetres in one frame, mid-gap. The viewer showed it; mean error hid it. `datafill_eval` now counts jumps: frames where the error's step changes by more than 20 mm. `blended` before and after, on seeds 1 / 2 / 3, which were not used for tuning:

| | Jumps before | Jumps after | Worst before, mm | Worst after, mm | Mean before, mm | Mean after, mm |
|---|---|---|---|---|---|---|
| Gaps up to 60 | 855 / 1292 / 838 | 34 / 23 / 16 | 607 / 743 / 260 | 59 / 32 / 40 | 12.62 / 11.13 / 8.21 | 11.70 / 10.23 / 8.15 |
| Gaps up to 300 | 917 / 1154 / 924 | 11 / 32 / 18 | 852 / 2471 / 2402 | 40 / 177 / 31 | 89.39 / 63.40 / 54.36 | 77.75 / 52.63 / 46.57 |

There were three causes:

- **Helpers changing.** Each set of helpers has its own offset, so switching sets moved the marker. The fill now steps from frame to frame using only helpers visible in both, and solves the whole gap at once from both ends.
- **The body's facing flipping.** All markers counted the same when fitting the body, so swinging arms blurred the average pose until the way it faced could spin round in one frame. Markers now count by how well they keep their place, so the trunk decides.
- **Weights changing in steps** when averaging methods in `blended`. They now change smoothly.

What is left is mostly corners at total dropouts, as linear interpolation has. The 177 mm case happens when the helpers lie almost in a line, which leaves their twist undetermined. `rigid` and `pca` still jump, and `combined` can where it uses them. They stay as they are, as plain reference methods. Models trained from `blended` before this change no longer match it and need retraining.

**Done when:** the best model beats every baseline in every gap-length row up to 300 frames, on seeds 1 to 3.

### Phase 4: Real data

- Convert the actual format to the project's CSV format, then inspect the data with `datafill_data` before training.
- Measure `N`, frame rate, noise and, if raw captures are available, real gap statistics. Tune the masker to match.
- Check whether the "clean" data was itself gap-filled. If so, exclude those spans from training loss and evaluation where they can be identified.
- Split by subject, never by window. `datafill_data` does this if each subject has its own folder.
- Training picks a recording at random, then a window within it. If recording lengths vary widely, weight the choice by length.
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
| [Gløersen and Federolf 2016](https://doi.org/10.1371/journal.pone.0152616), PCA on gait data | Weights markers by closeness to the missing one (Gaussian, 200 mm) and fills each marker separately. Median errors of 2-5 mm on real movement with gaps of 20-480 frames, against 12-116 mm for splines | On real movement PCA can be far better than our synthetic ranking suggests. Our version has no distance weights, so it is not a fair stand-in |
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

Phases 1 to 3 and the phase 5 model are complete, and so is the infrastructure for phase 4: a CSV recording format, dataset checks and summary, saved splits by subject, a tool that fills one file, and training and evaluation on files. It has been run only on synthetic recordings. When requesting the data, ask for a small sample file early, the answers to the questions above, and whether any gaps were already filled.
