// Kinematics parity: the compiled model in the browser against the pinned Python
// model, on qpos rows taken from a recorded trace.
//
//   ../.venv/bin/python tests/kinematics_reference.py
//   node tests/kinematics_parity.mjs
//
// The Python reference is MuJoCo 3.5.0 (the version the recorded runs used); the
// browser build is the npm package's single-threaded WebAssembly build (4.0.1).
// Both compile the same models/convoy.xml. mj_kinematics is pure kinematics, so
// the geom transforms should agree to rounding.
//
// Writes tests/out/kinematics-parity.txt.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const out = path.join(here, 'out');
const ref = JSON.parse(fs.readFileSync(path.join(out, 'kinematics-python.json'), 'utf8'));

const glueUrl = new URL(path.join(root, 'node_modules', '@mujoco', 'mujoco', 'mujoco.js'), import.meta.url).href;
const glue = await import(glueUrl);
const loadMujoco = glue.default || glue;
const wasm = new Uint8Array(fs.readFileSync(path.join(root, 'node_modules', '@mujoco', 'mujoco', 'mujoco.wasm')));
const mujoco = await loadMujoco({ wasmBinary: wasm });

const xml = fs.readFileSync(path.join(root, 'models', 'convoy.xml'), 'utf8');
const model = mujoco.MjModel.from_xml_string(xml);
const data = new mujoco.MjData(model);

const lines = [`Python MuJoCo ${ref.versions.mujoco} vs browser WebAssembly, same convoy.xml, mj_kinematics`];
let worst = 0;
for (const sample of ref.samples) {
  for (let i = 0; i < sample.qpos.length; i++) data.qpos[i] = sample.qpos[i];
  mujoco.mj_kinematics(model, data);
  let max = 0;
  for (let g = 0; g < ref.ngeom; g++) {
    for (let a = 0; a < 3; a++) {
      max = Math.max(max, Math.abs(data.geom_xpos[g * 3 + a] - sample.geom_xpos[g * 3 + a]));
    }
  }
  worst = Math.max(worst, max);
  lines.push(`tick ${sample.tick} (t ${sample.t} s): ${ref.ngeom} geoms, max |Δ| = ${max.toExponential(2)} m`);
}
const gz = fs.readdirSync(path.join(root, 'public', 'assets', 'traces')).filter((f) => f.endsWith('.json.gz'));
lines.push(`model compiled from models/convoy.xml; ${gz.length} traces shipped; worst difference ${worst.toExponential(2)} m`);
fs.writeFileSync(path.join(out, 'kinematics-parity.txt'), lines.join('\n') + '\n');
console.log(lines.join('\n'));
if (!(worst < 1e-6)) {
  console.error('kinematics differ by more than 1e-6 m');
  process.exit(1);
}
