# Viewer: rover convoy recorded runs

Vite + TypeScript viewer that replays the field suite's per-tick traces through
the compiled MuJoCo model. The production build is written to `../web-demo/`.

The viewer computes no physics and runs no controller. Each frame takes the
recorded `qpos` at the replay time, interpolates between the two ticks around it,
puts it into the compiled model and calls `mj_kinematics`; the geoms are drawn
from the model's own arrays. The two panels replay the learned controller's run
and D-MPC's run of the same course and seed, which is why the traces are the
important input.

## Requirements

- Node 22 and npm 10.
- Python 3.11 with the repository's pinned packages (only to regenerate the
  exported model, the routes or the traces; `models/` is checked in).
- The traces: `results/field-rerun/traces/` (see the repository README).

## Build

From the repository root:

```sh
python src/evaluate.py --suite field --record --out-dir results/field-rerun   # writes the traces
cd viewer
../.venv/bin/python tools/export_model.py        # models/convoy.xml, routes, actors, compiled arrays
npm install
npm run build                                    # prepare assets, type-check, build to ../web-demo
```

`scripts/prepare-assets.mjs` copies the MuJoCo WebAssembly build (npm package,
4.0.1, single-threaded), the model, the route arrays and the 24 traces into
`public/assets`, gzipping the wasm and recording SHA-256 hashes.

## The embed contract

The viewer is built to sit inside the portfolio's `Embed` block:

- it sets `window.__studioReady = true` once the first frame is drawn;
- it exposes `window.__getStudioState = () => ({ playing, paused })`;
- `#btn-play` toggles play and pause;
- `?paused=1` starts it paused, and it starts paused under
  `prefers-reduced-motion`;
- the replay clock uses a fixed-step accumulator with a clamped `dt`, so being
  held off screen by the parent costs nothing and does not jump on return;
- every asset URL is relative (`base: './'`).

The data files are fetched as gzipped bytes and decoded here, so the dev and
preview servers must serve them without `Content-Encoding: gzip`; the
`raw-gzip-files` plugin in `vite.config.ts` does that, as a static host does by
default.

## What the viewer shows

Both convoys start together and play the same course, direction and seed. The
controls pick the course (crest, figure-eight), the direction (forward, reverse),
the seed (71, 91, 111), the camera (chase, course) and the playback rate
(1×, 2×, 4×); the scrubber moves through the run. Each panel reads the slider
offset, the path error and the progress of its own run, and says whether the run
finished or where it stopped. The chart under the panels is the slider offset
over time for both runs.

## Tests

```sh
node tests/kinematics_parity.mjs   # after: ../.venv/bin/python tests/kinematics_reference.py
```

`tests/kinematics_parity.mjs` compares the browser build's `mj_kinematics` with
the pinned Python MuJoCo 3.5.0 on four rows of a recorded trace. The largest
difference over 18 geoms and four ticks is 8.9e-16 m. `tests/rng_*` is the numpy
1.26.4 random stream port (bit-identical on six seeds), groundwork for running
the learned controller live; nothing in this viewer calls it. The port is a
derivative of numpy (BSD-3-Clause); the two source files it was checked against
are kept in `tools/numpy-1.26.4/` beside numpy's licence.
