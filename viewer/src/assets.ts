// Asset loading. Everything is fetched relative to the document, so the build
// works unchanged at /, /rover-demo/ or any other sub-path.

import { gunzipSync } from 'fflate';

export type Mujoco = any;
type Loader = (options?: { wasmBinary?: Uint8Array }) => Promise<Mujoco>;

export type Packed = { dtype: string; shape: number[]; data: string };

export type RouteData = {
  s: Packed;
  xy: Packed;
  yaw: Packed;
  curvature: Packed;
  finish: number;
  span: number;
  figure8: boolean;
  scenario: Record<string, number | boolean | string>;
};

export type TraceFile = {
  header: Record<string, any>;
  columns: string[];
  dtype: string;
  shape: number[];
  data: string;
};

export type Assets = {
  mujoco: Mujoco;
  xml: string;
  routes: Record<'crest' | 'figure-eight', RouteData>;
  traceIndex: TraceIndexEntry[];
  manifest: {
    mujoco: { package: string; version: string; rawBytes: number; sha256: string };
    model: { file: string; bytes: number; sha256: string };
    traces: Array<{ file: string; bytes: number; sha256: string }>;
  };
};

export type TraceIndexEntry = {
  run: string;
  file: string;
  ticks: number;
  bytes: number;
  controller: string;
  direction: string;
  course: string;
  seed: number;
  success: number;
  stop: string;
  slide_rmse_cm: number;
};

function baseDir(): string {
  const url = new URL(document.baseURI);
  if (!url.pathname.endsWith('/')) url.pathname = url.pathname.replace(/[^/]*$/, '');
  return url.href;
}

async function fetchOk(url: string): Promise<Response> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}: ${url}`);
  return res;
}

async function fetchGzip(url: string): Promise<Uint8Array> {
  const res = await fetchOk(url);
  const buf = new Uint8Array(await res.arrayBuffer());
  // The dev and preview servers serve these files as they are (see the
  // raw-gzip-files plugin in vite.config.ts), so the bytes are still gzipped.
  return new Uint8Array(gunzipSync(buf));
}

export function unpackFloat(p: Packed): Float64Array | Float32Array {
  const bin = atob(p.data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return p.dtype === 'float64' ? new Float64Array(bytes.buffer) : new Float32Array(bytes.buffer);
}

export async function loadAssets(onProgress: (message: string) => void): Promise<Assets> {
  const base = baseDir();
  onProgress('Loading manifest');
  const manifest = await (await fetchOk(new URL('assets/manifest.json', base).href)).json();

  onProgress('Loading the recorded runs');
  const [wasm, xml, routes, traceIndex] = await Promise.all([
    fetchGzip(new URL('assets/mujoco.wasm.gz', base).href),
    (async () => (await fetchOk(new URL('assets/convoy.xml', base).href)).text())(),
    (async () => (await fetchOk(new URL('assets/routes-python.json', base).href)).json())(),
    (async () => (await fetchOk(new URL('assets/traces/index.json', base).href)).json())(),
  ]);

  onProgress('Starting MuJoCo');
  // The Emscripten glue is served as a static file, not bundled, so its own
  // `mujoco.wasm` URL is never resolved or emitted. wasmBinary is the gzipped
  // build decompressed above.
  const glueUrl = new URL('assets/mujoco.js', base).href;
  const glue = await import(/* @vite-ignore */ glueUrl);
  const loadMujoco = (glue.default || glue) as Loader;
  const mujoco = await loadMujoco({ wasmBinary: wasm });

  return { mujoco, xml, routes, traceIndex, manifest };
}

export async function loadTrace(file: string): Promise<TraceFile> {
  const url = new URL(`assets/traces/${file}`, baseDir()).href;
  const json = JSON.parse(new TextDecoder().decode(await fetchGzip(url)));
  return json as TraceFile;
}
