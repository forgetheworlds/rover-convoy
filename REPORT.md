# Portfolio branch: per-tick traces and the browser viewer

This branch adds a per-control-tick trace of every field-suite run and a browser
viewer that replays the traces through the compiled model. The viewer is what the
portfolio page embeds; the traces are what it reads.

## The traces

`src/traces.py` records one row per control tick. `src/evaluate.py` gained
`--record`, which writes `<out-dir>/traces/<run>.json.gz` for every run and an
`index.json` listing them. The default evaluation is unchanged.

A row holds 56 float32 values: the time, the 37 `qpos` entries in the model's
order (two free joints, the cargo's yaw and pitch, the slider, the steering,
spins and bogies of both rovers), and 18 telemetry values (both body speeds, the
four applied commands, route station and cross-track for both rovers, slider
velocity, controller step time, the D-MPC solver flags and the four raw actions).
The header carries the run's summary row, the scenario, the control rate, the
MuJoCo/numpy/Python versions and the commit. Files are gzipped JSON with the
float32 rows base64-encoded; `traces.py` documents the frames, including the
travel-frame swap in reverse runs.

The field suite (four courses, three seeds, both controllers) was re-run with
recording:

```sh
python src/evaluate.py --suite field --record --out-dir results/field-rerun --workers 6
```

The regenerated summary matches `results/field.csv` exactly on every result
column: of the 24 rows, success, stop reason, progress, time, slider RMSE, slider
peak and path peak all have a maximum difference of 0, so these traces are the
logs of those published runs. The timing columns differ (1.27–35.63 ms per step
against 0.38–13.98 ms) because they were measured on this host while the trace
writer was on.

24 traces, 1.2k ticks per crest run, 13.1 MB gzipped.

## The viewer

`viewer/` replays the traces; it computes no physics and runs no controller.
Each frame sets the interpolated `qpos` on the compiled model and calls
`mj_kinematics`. The rovers, the cargo and the load's travel are drawn from the
model's own geom arrays and joint positions.

The model is `models/convoy.xml` (the repository's model, copied) compiled by
the npm `@mujoco/mujoco` build. The Python runs used MuJoCo 3.5.0; npm's 3.6.0
build is pthread-only and needs cross-origin isolation, so the viewer uses the
single-threaded 4.0.1 build. `tests/kinematics_parity.mjs` compares the two on
four recorded ticks: the largest difference over 18 geoms is 8.9e-16 m, so the
drawn transforms are the pinned model's transforms. The terrain is drawn from
the ridge formula in `environment.py` (the same formula that fills the model's
height field), and both rovers sit the same 0.61 m above it as they do in the
recorded run.

`tests/rng_*` ports numpy 1.26.4's PCG64 and normal stream exactly (six seeds,
1000 uniforms and 12000 normals each, bit-identical) and is groundwork for
running the learned controller live. Nothing in this viewer calls it.

## Checks run

- The four controller/seed panels for both courses play without console errors
  at 1440×900 and 390×844; the mobile layout has no horizontal overflow.
- Inside the portfolio's `Embed`: the iframe reaches `window.__studioReady`,
  plays when scrolled into view, is paused while off screen, and the poster
  links to the demo on narrow viewports.
- `npx tsc --noEmit` and `npm run build` pass; the built folder is 25 MB
  (13 MB of it the traces).

## Not in this branch

The learned controller does not run in the browser. Doing that needs the 96-dim
observation builder ported (the leader preview, the pose-only substitutions and
the route math) and the plant checked against Python at the same version, which
the single-threaded WebAssembly build does not match exactly. D-MPC cannot run
live at all without a nonlinear solver. The viewer therefore shows recorded runs
of both controllers, which is what the page says.
