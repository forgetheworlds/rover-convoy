// RNG parity: the TypeScript PCG64/ziggurat port against numpy 1.26.4's draws.
//
//   ../.venv/bin/python tests/rng_reference.py
//   npx esbuild src/rng.ts --bundle --platform=node --format=esm --outfile=tests/out/rng.mjs
//   node tests/rng_parity.mjs
//
// Reports the number of bit-identical values and the largest absolute
// difference for every seed. Writes tests/out/rng-parity.txt.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { PCG64, seedSequencePool } from './out/rng.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const ref = JSON.parse(fs.readFileSync(path.join(here, 'out', 'rng-python.json'), 'utf8'));

const lines = [`numpy ${ref.numpy} reference vs TypeScript port`];

// Python's float.hex() string ('-0x1.8p-6') to the same IEEE double. Every
// hex digit is an exact binary fraction and the 53-bit sum is exact.
function hexFloat(s) {
  const m = /^(-?)0x1\.([0-9a-f]*)p([-+]?\d+)$/i.exec(s);
  if (!m) throw new Error(`bad hex float ${s}`);
  let frac = 0;
  for (let k = 0; k < m[2].length; k++) frac += parseInt(m[2][k], 16) / 16 ** (k + 1);
  const value = (1 + frac) * 2 ** Number(m[3]);
  return m[1] === '-' ? -value : value;
}

let mismatches = 0;
let worst = 0;
for (const row of ref.seeds) {
  const pool = seedSequencePool(row.seed);
  const poolOk = pool.length === row.pool.length && pool.every((v, i) => v === row.pool[i]);
  const rng = new PCG64(row.seed);
  const st = rng.export();
  const stateOk = st.state === BigInt(row.state) && st.inc === BigInt(row.inc);
  let uniformMismatch = 0;
  for (let i = 0; i < ref.uniforms; i++) {
    const want = hexFloat(row.uniforms[i]);
    const got = rng.nextDouble();
    if (!Object.is(got, want)) uniformMismatch++;
  }
  let normalMismatch = 0;
  let seedWorst = 0;
  const n = rng.normal(0, 0.022, ref.normals);
  for (let i = 0; i < ref.normals; i++) {
    const want = hexFloat(row.normals[i]);
    if (!Object.is(n[i], want)) {
      normalMismatch++;
      seedWorst = Math.max(seedWorst, Math.abs(n[i] - want));
    }
  }
  worst = Math.max(worst, seedWorst);
  mismatches += uniformMismatch + normalMismatch + (poolOk ? 0 : 1) + (stateOk ? 0 : 1);
  lines.push(
    `seed ${row.seed}: pool ${poolOk ? 'exact' : 'DIFFERS'}, state ${stateOk ? 'exact' : 'DIFFERS'}, ` +
    `uniforms ${ref.uniforms - uniformMismatch}/${ref.uniforms} bit-identical, ` +
    `normals ${ref.normals - normalMismatch}/${ref.normals} bit-identical` +
    (normalMismatch ? `, largest difference ${seedWorst.toExponential(3)}` : ''),
  );
}
lines.push(mismatches === 0
  ? `PASS: every value bit-identical to numpy ${ref.numpy}`
  : `FAIL: ${mismatches} values differ, largest absolute difference ${worst.toExponential(3)}`);
fs.writeFileSync(path.join(here, 'out', 'rng-parity.txt'), lines.join('\n') + '\n');
console.log(lines.join('\n'));
process.exit(mismatches === 0 ? 0 : 1);
