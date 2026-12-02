// NumPy's random stream, reproduced bit for bit: SeedSequence -> PCG64 ->
// Generator.normal. The scenario's pose noise in environment.py is drawn from
// gymnasium's np_random, which is exactly this generator seeded with the
// episode seed, so a browser run with seed 1071 draws the same noise as the
// Python run with seed 1071.
//
// Ported from numpy 1.26.4 (BSD 3-Clause):
//   numpy/random/bit_generator.pyx         SeedSequence, hashmix, mix, generate_state
//   numpy/random/src/pcg64/pcg64.h,.c     pcg64 step, XSL-RR output, set_seed
//   numpy/random/src/distributions/distributions.c  random_standard_normal
// and the ziggurat tables in ./ziggurat.ts.

import { FI_DOUBLE, KI_DOUBLE, WI_DOUBLE, ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_R } from './ziggurat';

const INIT_A = 0x43b0d7e5;
const MULT_A = 0x931e8875;
const INIT_B = 0x8b51f9dd;
const MULT_B = 0x58f38ded;
const MIX_MULT_L = 0xca01f9dd;
const MIX_MULT_R = 0x4973f715;
const XSHIFT = 16;

const u32 = (x: number): number => x >>> 0;

/** SeedSequence(seed).pool for a non-negative integer seed, pool size 4, no spawn key. */
export function seedSequencePool(seed: number | bigint): number[] {
  const n0 = typeof seed === 'bigint' ? seed : BigInt(Math.trunc(seed));
  if (n0 < 0n) throw new Error('seed must be non-negative');
  const entropy: number[] = [];
  if (n0 === 0n) entropy.push(0);
  let n = n0;
  while (n > 0n) {
    entropy.push(Number(n & 0xffffffffn));
    n >>= 32n;
  }
  const hashConst = { c: INIT_A };
  const hashmix = (value: number): number => {
    let v = u32(value ^ hashConst.c);
    hashConst.c = u32(Math.imul(hashConst.c, MULT_A));
    v = u32(Math.imul(v, hashConst.c));
    return u32(v ^ (v >>> XSHIFT));
  };
  const mix = (x: number, y: number): number => {
    const r = u32(u32(Math.imul(MIX_MULT_L, x)) - u32(Math.imul(MIX_MULT_R, y)));
    return u32(r ^ (r >>> XSHIFT));
  };
  const poolSize = 4;
  const mixer = new Array<number>(poolSize).fill(0);
  for (let i = 0; i < poolSize; i++) mixer[i] = hashmix(i < entropy.length ? entropy[i] : 0);
  for (let iSrc = 0; iSrc < poolSize; iSrc++) {
    for (let iDst = 0; iDst < poolSize; iDst++) {
      if (iSrc !== iDst) mixer[iDst] = mix(mixer[iDst], hashmix(mixer[iSrc]));
    }
  }
  for (let iSrc = poolSize; iSrc < entropy.length; iSrc++) {
    for (let iDst = 0; iDst < poolSize; iDst++) mixer[iDst] = mix(mixer[iDst], hashmix(entropy[iSrc]));
  }
  return mixer;
}

/** SeedSequence.generate_state(nWords, uint64): 32-bit hashing, then little-endian pairs. */
export function generateStateU64(pool: number[], nWords: number): bigint[] {
  const n32 = nWords * 2;
  const state = new Array<number>(n32).fill(0);
  let hashConst = INIT_B;
  for (let iDst = 0; iDst < n32; iDst++) {
    let dataVal = pool[iDst % pool.length];
    dataVal = u32(dataVal ^ hashConst);
    hashConst = u32(Math.imul(hashConst, MULT_B));
    dataVal = u32(Math.imul(dataVal, hashConst));
    state[iDst] = u32(dataVal ^ (dataVal >>> XSHIFT));
  }
  const out: bigint[] = [];
  for (let k = 0; k < nWords; k++) out.push(BigInt(state[2 * k]) | (BigInt(state[2 * k + 1]) << 32n));
  return out;
}

const MULT128 = (2549297995355413924n << 64n) | 4865540595714422341n;
const MASK64 = (1n << 64n) - 1n;
const MASK128 = (1n << 128n) - 1n;

const rotr64 = (x: bigint, rot: number): bigint => (x >> BigInt(rot)) | ((x << BigInt((64 - rot) & 63)) & MASK64);

/** numpy.random.PCG64 seeded through SeedSequence, as BitGenerator(seed) does. */
export class PCG64 {
  private state = 0n;
  private inc = 0n;

  constructor(seed: number | bigint) {
    const val = generateStateU64(seedSequencePool(seed), 4);
    const initstate = (val[0] << 64n) | val[1];
    const initseq = (val[2] << 64n) | val[3];
    this.state = 0n;
    this.inc = ((initseq << 1n) | 1n) & MASK128;
    this.step();
    this.state = (this.state + initstate) & MASK128;
    this.step();
  }

  private step(): void {
    this.state = (this.state * MULT128 + this.inc) & MASK128;
  }

  /** The 128-bit state and increment, as numpy reports them (state, inc). */
  export(): { state: bigint; inc: bigint } {
    return { state: this.state, inc: this.inc };
  }

  nextU64(): bigint {
    this.step();
    const hi = this.state >> 64n;
    const lo = this.state & MASK64;
    return rotr64(hi ^ lo, Number(hi >> 58n));
  }

  /** next_double: uint64_to_double. */
  nextDouble(): number {
    return Number(this.nextU64() >> 11n) * (1.0 / 9007199254740992.0);
  }

  /** random_standard_normal: the double ziggurat of Marsaglia and Tsang as numpy implements it. */
  standardNormal(): number {
    for (;;) {
      let r = this.nextU64();
      const idx = Number(r & 0xffn);
      r >>= 8n;
      const sign = Number(r & 1n);
      const rabs = Number((r >> 1n) & 0xfffffffffffffn);
      let x = rabs * WI_DOUBLE[idx];
      if (sign & 1) x = -x;
      if (rabs < KI_DOUBLE[idx]) return x;
      if (idx === 0) {
        for (;;) {
          // 1.0 - U avoids log(0); numpy's npy_log1p is log1p.
          const xx = -ZIGGURAT_NOR_INV_R * Math.log1p(-this.nextDouble());
          const yy = -Math.log1p(-this.nextDouble());
          if (yy + yy > xx * xx) {
            return ((rabs >> 8) & 1) ? -(ZIGGURAT_NOR_R + xx) : ZIGGURAT_NOR_R + xx;
          }
        }
      } else if (((FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * this.nextDouble() + FI_DOUBLE[idx]) < Math.exp(-0.5 * x * x)) {
        return x;
      }
    }
  }

  /** Generator.normal(loc, scale, n): loc + scale * standard_normal, C order. */
  normal(loc: number, scale: number, n: number): Float64Array {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = loc + scale * this.standardNormal();
    return out;
  }
}
