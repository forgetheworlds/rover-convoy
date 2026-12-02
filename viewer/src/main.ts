// Two recorded runs of the same course and seed, played side by side: the
// learned controller's run and D-MPC's run, both from the repository's
// evaluation (src/evaluate.py --suite field --record, commit 64a8988). Every
// frame is a recorded tick: the qpos goes into the compiled MuJoCo model and
// mj_kinematics places the geoms. No physics runs here.

import type { MjData, MjModel } from '@mujoco/mujoco';
import './style.css';
import { loadAssets, loadTrace, type Assets, type TraceIndexEntry } from './assets';
import { Run } from './traces';
import { Stage } from './stage';
import { buildCourse, type Course } from './terrain';

declare global {
  interface Window {
    __studioReady?: boolean;
    __getStudioState?: () => { playing: boolean; paused: boolean };
  }
}

const $ = <T extends Element>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing #${id}`);
  return el as unknown as T;
};

const params = new URLSearchParams(location.search);
const startPaused = params.get('paused') === '1' || matchMedia('(prefers-reduced-motion: reduce)').matches;

type Side = {
  stage: Stage;
  data: MjData;
  run: Run | null;
  canvas: HTMLElement;
  slider: HTMLElement;
  lateral: HTMLElement;
  progress: HTMLElement;
  status: HTMLElement;
};

const state = {
  assets: null as Assets | null,
  model: null as MjModel | null,
  mujoco: null as any,
  course: 'crest' as 'crest' | 'figure-eight',
  direction: 'forward' as 'forward' | 'reverse',
  seed: 71,
  camera: 'chase' as 'course' | 'chase',
  playing: !startPaused,
  rate: 2,
  t: 0,
  tMax: 0,
  sides: [] as Side[],
  courseData: null as Course | null,
};

function setPlaying(value: boolean): void {
  state.playing = value;
  const button = $<HTMLButtonElement>('btn-play');
  button.textContent = value ? 'Pause' : 'Play';
  button.setAttribute('aria-pressed', String(!value));
}

function setRate(rate: number): void {
  state.rate = rate;
  for (const el of document.querySelectorAll<HTMLButtonElement>('.rate')) {
    el.setAttribute('aria-pressed', String(Number(el.dataset.rate) === rate));
  }
}

function entry(kind: 'learned' | 'mpc', course: string, direction: string, seed: number): TraceIndexEntry | undefined {
  const controller = kind === 'learned' ? 'learned-pose-only' : 'vtr3-mpc';
  return state.assets?.traceIndex.find(
    (e) => e.controller === controller && e.course === course && e.direction === direction && e.seed === seed,
  );
}

async function loadSelection(): Promise<void> {
  const assets = state.assets;
  if (!assets || !state.model) return;
  setPlaying(false);
  $<HTMLElement>('loading').textContent = 'Loading the recorded runs';
  $<HTMLElement>('loading').hidden = false;

  const courseKey = `field-envelope-${state.course}`;
  const picked: Array<{ side: Side; entry: TraceIndexEntry | undefined }> = [
    { side: state.sides[0], entry: entry('learned', courseKey, state.direction, state.seed) },
    { side: state.sides[1], entry: entry('mpc', courseKey, state.direction, state.seed) },
  ];
  const runs = await Promise.all(
    picked.map(async ({ entry: e }) => (e ? new Run(await loadTrace(e.file)) : null)),
  );

  // The terrain: the ridge the Python environment wrote for this course and direction.
  const route = assets.routes[state.course];
  const course = buildCourse(route, state.direction === 'reverse');
  state.courseData = course;

  picked.forEach(({ side }, i) => {
    side.run = runs[i];
    side.stage.setModel(state.model as MjModel, side.data, course);
  });

  state.tMax = Math.max(0, ...runs.map((r) => (r ? r.endTime : 0)));
  state.t = 0;
  drawChart();
  $('duration').textContent = `${state.tMax.toFixed(1)} s of recorded run`;
  $<HTMLElement>('loading').hidden = true;
  apply(0);
  setPlaying(!startPaused);
  render();
}

function apply(dt: number): void {
  if (state.playing) {
    state.t = Math.min(state.tMax, state.t + dt * state.rate);
    if (state.t >= state.tMax) setPlaying(false);
  }
  const scrub = $<HTMLInputElement>('scrub');
  scrub.value = String(state.tMax > 0 ? Math.round((state.t / state.tMax) * 1000) : 0);
  $('clock').textContent = `${state.t.toFixed(1)} s`;

  state.sides.forEach((side) => {
    const run = side.run;
    if (!run) return;
    const sample = run.sample(state.t);
    const data = side.data;
    for (let i = 0; i < sample.qpos.length; i++) data.qpos[i] = sample.qpos[i];
    state.mujoco.mj_kinematics(state.model, data);
    side.stage.update(data);
    side.stage.aim(state.camera, data);
    side.slider.textContent = `${(sample.slider * 100).toFixed(1)} cm`;
    side.lateral.textContent = `${(Math.abs(sample.lateralLead) * 100).toFixed(1)} cm`;
    side.progress.textContent = `${Math.max(sample.progressLead, sample.progressFollow).toFixed(1)} m`;
    if (!run.finished && !sample.running) {
      side.status.textContent = `stopped at ${Number(run.header.progress_m).toFixed(1)} m · ${run.stop}`;
    } else if (state.t >= run.endTime) {
      side.status.textContent = run.finished ? 'finished' : `stopped at ${Number(run.header.progress_m).toFixed(1)} m · ${run.stop}`;
    } else {
      side.status.textContent = `${run.finished ? 'recording' : 'recording, will stop'} · ${(sample.leadSpeed * 100).toFixed(0)} cm/s`;
    }
  });
  drawCursor();
}

function render(): void {
  for (const side of state.sides) side.stage.render();
}

function drawChart(): void {
  const svg = $<SVGSVGElement>('chart');
  const width = 920;
  const height = 132;
  const pad = { left: 46, right: 16, top: 18, bottom: 24 };
  const runs = state.sides.map((s) => s.run).filter((r): r is Run => Boolean(r));
  const maxSlider = Math.max(0.06, ...runs.map((r) => Math.max(...r.sliderSeries(2).map(([, v]) => Math.abs(v)))));
  const bound = Math.ceil(maxSlider * 100 / 5) * 5;
  const tMax = Math.max(1, state.tMax);
  const x = (t: number) => pad.left + (t / tMax) * (width - pad.left - pad.right);
  const y = (v: number) => pad.top + (height - pad.top - pad.bottom) * (0.5 - (v * 100) / (2 * bound));
  const paths = state.sides.map((side, i) => {
    const series = side.run ? side.run.sliderSeries(4) : [];
    const d = series.map(([t, v], k) => `${k === 0 ? 'M' : 'L'} ${x(t).toFixed(1)} ${y(v).toFixed(1)}`).join(' ');
    return `<path class="chart-line ${i === 0 ? 'is-learned' : 'is-mpc'}" d="${d}" />`;
  });
  const ticks = [-bound, 0, bound].map(
    (v) => `<line class="chart-grid" x1="${pad.left}" x2="${width - pad.right}" y1="${y(v / 100)}" y2="${y(v / 100)}" />` +
      `<text class="chart-tick" x="${pad.left - 6}" y="${y(v / 100) + 3}" text-anchor="end">${v}</text>`,
  );
  const timeTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => {
    const t = tMax * f;
    return `<line class="chart-grid" x1="${x(t)}" x2="${x(t)}" y1="${pad.top}" y2="${height - pad.bottom}" />` +
      `<text class="chart-tick" x="${x(t)}" y="${height - 6}" text-anchor="middle">${t.toFixed(0)}</text>`;
  });
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.innerHTML =
    `<text class="chart-label" x="${pad.left}" y="10">slider offset (cm) against time (s)</text>` +
    ticks.join('') + timeTicks.join('') + paths.join('') +
    `<line id="cursor" class="chart-cursor" x1="0" x2="0" y1="${pad.top}" y2="${height - pad.bottom}" />`;
}

function drawCursor(): void {
  const cursor = document.getElementById('cursor');
  if (!cursor) return;
  const pad = { left: 46, right: 16 };
  const tMax = Math.max(1, state.tMax);
  const x = pad.left + (state.t / tMax) * (920 - pad.left - pad.right);
  cursor.setAttribute('x1', String(x));
  cursor.setAttribute('x2', String(x));
}

function bootSides(): void {
  state.sides = [
    {
      stage: new Stage($('stage-learned')),
      data: null as unknown as MjData,
      run: null,
      canvas: $('stage-learned'),
      slider: $('slider-learned'),
      lateral: $('lateral-learned'),
      progress: $('progress-learned'),
      status: $('status-learned'),
    },
    {
      stage: new Stage($('stage-mpc')),
      data: null as unknown as MjData,
      run: null,
      canvas: $('stage-mpc'),
      slider: $('slider-mpc'),
      lateral: $('lateral-mpc'),
      progress: $('progress-mpc'),
      status: $('status-mpc'),
    },
  ];
  for (const side of state.sides) side.data = new state.mujoco.MjData(state.model);
}

async function main(): Promise<void> {
  const loading = $('loading');
  state.assets = await loadAssets((message) => { loading.textContent = message; });
  state.mujoco = state.assets.mujoco;
  state.model = state.mujoco.MjModel.from_xml_string(state.assets.xml);

  bootSides();
  window.addEventListener('resize', () => {
    for (const side of state.sides) side.stage.resize();
    render();
  });

  $('course').addEventListener('change', async (event) => {
    state.course = (event.target as HTMLSelectElement).value as 'crest' | 'figure-eight';
    await loadSelection();
  });
  $('direction').addEventListener('change', async (event) => {
    state.direction = (event.target as HTMLSelectElement).value as 'forward' | 'reverse';
    await loadSelection();
  });
  $('seed').addEventListener('change', async (event) => {
    state.seed = Number((event.target as HTMLSelectElement).value);
    await loadSelection();
  });
  $('camera').addEventListener('change', (event) => {
    state.camera = (event.target as HTMLSelectElement).value as 'course' | 'chase';
    render();
  });
  $('btn-play').addEventListener('click', () => setPlaying(!state.playing));
  for (const el of document.querySelectorAll<HTMLButtonElement>('.rate')) {
    el.addEventListener('click', () => setRate(Number(el.dataset.rate)));
  }
  const scrub = $<HTMLInputElement>('scrub');
  scrub.addEventListener('input', () => {
    state.t = (Number(scrub.value) / 1000) * state.tMax;
    apply(0);
    render();
  });

  setRate(state.rate);
  await loadSelection();

  let last = performance.now();
  window.__studioReady = false;
  const frame = (now: number): void => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    apply(dt);
    render();
    window.__studioReady = true;
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  window.__getStudioState = () => ({ playing: state.playing, paused: !state.playing });
}

window.__studioReady = false;
main().catch((error) => {
  const loading = document.getElementById('loading');
  if (loading) loading.textContent = `Failed: ${error instanceof Error ? error.message : String(error)}`;
  console.error(error);
});
