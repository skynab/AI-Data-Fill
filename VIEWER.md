# Plan: fill viewer

Status: V1 and V2 are done. V3 is optional. Checked only on synthetic recordings.

A 3D viewer for checking filled recordings by eye. It should answer two questions quickly: **what was filled**, and **which fills look wrong**. The second matters most on real captures, where there is no true position to score against.

## How it works

```bash
./build/datafill_view --raw gappy.csv --filled filled.csv --out check.html
```

The tool compares the two recordings and writes one HTML file that opens in any browser. A point is *filled* if it is missing in the raw file and present in the filled one, so this works with any method, including fills made by other software once converted to our CSV format.

- **Why a web page:** nothing to install, no graphics library in the C++ build, works on any platform, and one file is easy to send to a colleague. WebGL draws this many points easily.
- **No outside code or network access.** The page holds its own drawing code and data, so captures never leave the machine.
- **The page contains the motion data.** Share it only where the recording itself could be shared.

A native window would suit live or very long captures better. It is not needed for reviewing files.

## What you see

### One view (default)

All markers in one 3D scene on a dark background, with a floor grid.

| Marker | Look |
|---|---|
| Measured | White |
| Filled | Green and slightly larger, so it does not rely on colour alone |
| Still missing | Not drawn; counted and listed by name |
| Filled and flagged by a check | Orange |
| True position, if given | Small red dot, joined to the filled marker by a line showing the error |

### Split view (press `S`)

Raw on the left, filled on the right, with one shared camera and timeline. On the left, markers vanish during gaps.

The single view is the default because the colour change is easier to spot than comparing two pictures. Split is better for judging whether the motion as a whole looks natural.

### Controls

- Play, pause, step one frame, and slow down to a tenth of real time.
- Orbit, pan, zoom, and follow the body.
- **Gap timeline:** one row per marker with gaps, green where filled, grey where still missing, orange where flagged. Click to jump there.
- **Next and previous gap** keys. Each jump starts shortly before the gap and loops over it.
- **Trail:** the selected marker's path before, through and after the gap, in the same colours. Jumps and corners show up here better than in motion.
- Optional lines between markers of the same segment, if the file has segments.

## Checks

The viewer lists every gap, most suspicious first, so nobody has to watch a whole recording. None of these need the true position:

| Check | Catches |
|---|---|
| Measured points unchanged | A broken fill. Reported as an error at the top of the page |
| Jump where a gap starts or ends | A fill that does not meet the measured track |
| Speed or acceleration well above that marker's usual range | Spikes and jitter |
| Distance to the markers that normally move with it | A marker drifting off the body |
| No nearby marker visible for most of the gap | Fills with little evidence behind them, even if they look smooth. Listed as "hard to check", not flagged |

Flags mean "look here", not "wrong". Limits are set relative to how each marker moves when measured, and need tuning on real data.

### How much they catch

Share of filled gaps flagged, by the largest true error in the gap. Synthetic seed 7, not used to choose the limits; gaps up to 60 and up to 300 frames together:

| Largest error | `blended` | `combined` |
|---|---|---|
| Under 5 mm (false alarms) | 0.1% | 0.2% |
| Over 60 mm, a nearby marker visible for most of the gap | 81% | 79% |
| Over 60 mm, no nearby marker for most of it | 30% | 10% |

Before its jumps were fixed, `blended` was caught 99% and 68% of the time: smoother fills are harder to catch.

**No flag does not mean the fill is right.** A smooth fill with no nearby marker visible gives the checks nothing to go on, which is why those gaps are listed straight after the flagged ones.

## Phases

### V1: See the fills (done)

- `datafill_view`, both views, colours, playback, gap timeline, and next/previous gap.
- Refuses files that differ in markers, frame rate or length. Reports any measured point that changed.
- `--start` and `--frames` to export part of a long recording.

**Done when:** a synthetic recording filled by `datafill_fill` opens in the browser, the coloured markers match the gaps in the raw file exactly, and it plays smoothly at full speed.

**Checked:** the page's states, positions and timeline match the CSV files exactly for a 1000-frame, 45-marker recording. On screen, 3,361 markers standing clear of others had the right colour, and none on the raw side was green. Playback kept up with 120 fps. Tried in one browser only (Chromium).

### V2: Find the bad ones (done)

- The checks above, the ranked gap list, orange flags and trails.
- `--truth clean.csv` for the red true positions and the error in millimetres.

**Done when:** a set of deliberately damaged fills (a jump, a spike, a drift) is flagged and ranked above the good ones.

**Checked:** in the tests, all three rank above every good fill. In a demo with the same faults added to a `blended` fill, from before its jumps were fixed, all three were flagged, and so was every fill more than 40 mm off.

### V3: Compare methods, if useful

- Several fills of the same recording, each with its own colour, switched on and off.

Not planned: editing fills by hand, or accepting and rejecting them in the page. Either would make it an editor, so decide that separately.

## Design notes

- The comparison and checks are C++ library code with unit tests. The page only displays results, so the logic is tested without a browser.
- The page stores the filled positions once, plus a flag per point for measured, filled or missing; the raw view is drawn from the same data.
- Rough size at 45 markers and 120 fps: about 5 MB per minute of motion. Hence `--start` and `--frames`.
- Testing: unit tests for the comparison and checks, then a manual check of the page in a browser.

## Open questions

| Question | Default if not answered |
|---|---|
| Who will use it: developers, or people reviewing captures? | Developers first; keep it simple enough for both |
| Are recordings longer than about 10 minutes normal? | No; export part of longer ones |
| Will props or several people appear in one recording? | One body. More would work, but colours show fill state, not identity |
