// Copies and compresses the runtime assets into public/assets.
//
//   - the official MuJoCo WebAssembly build used by the viewer, gzipped, with its
//     unmodified Emscripten glue served as a static file
//   - the repository's model (models/convoy.xml, exported by tools/export_model.py)
//   - the route arrays the Python Route built (models/routes-python.json)
//   - the recorded per-tick traces of the field suite
//     (results/field-rerun/traces/*.json.gz, written by src/evaluate.py --record)
//   - a manifest with SHA-256 hashes of every output asset
//
// Run from viewer/:  node scripts/prepare-assets.mjs [--repo ..]

import { createHash } from 'node:crypto';
import { gzipSync } from 'node:zlib';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const repoArg = process.argv.indexOf('--repo');
const repo = path.resolve(root, repoArg >= 0 ? process.argv[repoArg + 1] : '..');
const outDir = path.join(root, 'public', 'assets');
const tracesDir = path.join(repo, 'results', 'field-rerun', 'traces');

const sha = (buf) => createHash('sha256').update(buf).digest('hex');
const gz = (buf) => gzipSync(buf, { level: 9 });

function reset(dir) {
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(path.join(dir, 'traces'), { recursive: true });
}

reset(outDir);

const manifest = { mujoco: {}, model: {}, routes: {}, traces: [] };

// MuJoCo: the glue is copied unmodified and imported at run time so Vite cannot
// inline the wasm next to it; the module starts from the gzipped binary.
const pkgDir = path.join(root, 'node_modules', '@mujoco', 'mujoco');
const pkg = JSON.parse(fs.readFileSync(path.join(pkgDir, 'package.json'), 'utf8'));
fs.copyFileSync(path.join(pkgDir, 'mujoco.js'), path.join(outDir, 'mujoco.js'));
const wasm = fs.readFileSync(path.join(pkgDir, 'mujoco.wasm'));
const wasmGz = gz(wasm);
fs.writeFileSync(path.join(outDir, 'mujoco.wasm.gz'), wasmGz);
manifest.mujoco = {
  package: pkg.name,
  version: pkg.version,
  glueBytes: fs.statSync(path.join(outDir, 'mujoco.js')).size,
  rawBytes: wasm.length,
  gzipBytes: wasmGz.length,
  sha256: sha(wasm),
};

// The model and the routes, exported from the pinned Python sources.
const modelFile = path.join(root, 'models', 'convoy.xml');
const modelBuf = fs.readFileSync(modelFile);
fs.writeFileSync(path.join(outDir, 'convoy.xml'), modelBuf);
manifest.model = { file: 'convoy.xml', bytes: modelBuf.length, sha256: sha(modelBuf) };

const routesFile = path.join(root, 'models', 'routes-python.json');
const routesBuf = fs.readFileSync(routesFile);
fs.writeFileSync(path.join(outDir, 'routes-python.json'), routesBuf);
manifest.routes = { file: 'routes-python.json', bytes: routesBuf.length, sha256: sha(routesBuf) };

// The recorded traces, as the suite wrote them (already gzipped).
if (!fs.existsSync(tracesDir)) {
  throw new Error(`${tracesDir} is missing: run "python src/evaluate.py --suite field --record" in the repository first`);
}
for (const file of fs.readdirSync(tracesDir).filter((f) => f.endsWith('.json.gz')).sort()) {
  const buf = fs.readFileSync(path.join(tracesDir, file));
  fs.writeFileSync(path.join(outDir, 'traces', file), buf);
  manifest.traces.push({ file, bytes: buf.length, sha256: sha(buf) });
}
fs.copyFileSync(path.join(tracesDir, 'index.json'), path.join(outDir, 'traces', 'index.json'));

fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');

const total = (dir) => fs.readdirSync(dir, { withFileTypes: true }).reduce((n, e) => {
  const p = path.join(dir, e.name);
  return n + (e.isDirectory() ? total(p) : fs.statSync(p).size);
}, 0);

console.log(`assets: ${(total(outDir) / 1e6).toFixed(2)} MB`);
console.log(`  wasm ${(wasmGz.length / 1e6).toFixed(2)} MB gzip from ${(wasm.length / 1e6).toFixed(2)} MB (MuJoCo ${pkg.version})`);
console.log(`  model ${(modelBuf.length / 1e3).toFixed(1)} kB, routes ${(routesBuf.length / 1e3).toFixed(1)} kB`);
console.log(`  ${manifest.traces.length} traces, ${(manifest.traces.reduce((n, t) => n + t.bytes, 0) / 1e6).toFixed(2)} MB`);
