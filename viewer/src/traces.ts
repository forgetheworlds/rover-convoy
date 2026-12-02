// One recorded run: a per-control-tick trace written by src/traces.py in the
// repository (evaluate.py --record). Row k holds the state after the k-th control
// step and the action that produced it; row 0 is the state right after reset.
//
// Frames. The 37 qpos columns are MuJoCo joint positions in the world frame. The
// telemetry columns are in the direction-of-travel frame (in a reverse run the
// travel-frame leader is the `follow` body), see traces.py.

import type { TraceFile } from './assets';

export const QPOS_NAMES = [
  'lead_x', 'lead_y', 'lead_z', 'lead_qw', 'lead_qx', 'lead_qy', 'lead_qz',
  'cargo_yaw', 'cargo_pitch', 'slider',
  'lead_front_left_steer', 'lead_front_left_spin', 'lead_left_bogie_pitch',
  'lead_middle_left_spin', 'lead_rear_left_spin',
  'lead_front_right_steer', 'lead_front_right_spin', 'lead_right_bogie_pitch',
  'lead_middle_right_spin', 'lead_rear_right_spin',
  'follow_x', 'follow_y', 'follow_z', 'follow_qw', 'follow_qx', 'follow_qy', 'follow_qz',
  'follow_front_left_steer', 'follow_front_left_spin', 'follow_left_bogie_pitch',
  'follow_middle_left_spin', 'follow_rear_left_spin',
  'follow_front_right_steer', 'follow_front_right_spin', 'follow_right_bogie_pitch',
  'follow_middle_right_spin', 'follow_rear_right_spin',
] as const;

export const TELEMETRY_NAMES = [
  'lead_speed', 'follow_speed',
  'cmd_lead_speed', 'cmd_lead_steer', 'cmd_follow_speed', 'cmd_follow_steer',
  'progress_lead', 'progress_follow', 'lateral_lead', 'lateral_follow',
  'slider_velocity', 'step_ms', 'lead_ok', 'follow_ok',
  'action_lead_speed', 'action_lead_steer', 'action_follow_speed', 'action_follow_steer',
] as const;

const QPOS = QPOS_NAMES.length; // 37
const COLUMNS = 1 + QPOS + TELEMETRY_NAMES.length; // 56
const SLIDER = 1 + QPOS_NAMES.indexOf('slider');
const LEAD_QUAT = 1 + QPOS_NAMES.indexOf('lead_qw');
const FOLLOW_QUAT = 1 + QPOS_NAMES.indexOf('follow_qw');

function decodeBase64Float32(data: string): Float32Array {
  const bin = atob(data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export type Sample = {
  time: number;
  qpos: Float64Array;
  slider: number;
  leadSpeed: number;
  followSpeed: number;
  progressLead: number;
  progressFollow: number;
  lateralLead: number;
  lateralFollow: number;
  /** True while the run still had ticks left; false once it has stopped early. */
  running: boolean;
};

export class Run {
  readonly header: Record<string, any>;
  readonly columns: string[];
  readonly rows: Float32Array;
  readonly ticks: number;
  readonly endTime: number;

  constructor(file: TraceFile) {
    this.header = file.header;
    this.columns = file.columns;
    if (file.shape.length !== 2 || file.shape[1] !== COLUMNS) {
      throw new Error(`trace has shape ${file.shape}, expected [ticks, ${COLUMNS}]`);
    }
    this.rows = decodeBase64Float32(file.data);
    this.ticks = file.shape[0];
    this.endTime = this.rows[(this.ticks - 1) * COLUMNS];
  }

  get label(): string {
    return this.header.controller === 'learned-pose-only' ? 'Learned (pose-only)' : 'D-MPC (paper)';
  }

  get finished(): boolean {
    return Number(this.header.success) === 1;
  }

  get stop(): string {
    return String(this.header.stop || '');
  }

  /** The two consecutive ticks around `t`, and the fraction between them. */
  private bracket(t: number): [number, number, number] {
    const clamped = Math.max(0, Math.min(this.endTime, t));
    let lo = 0;
    let hi = this.ticks - 1;
    if (clamped >= this.endTime) return [hi, hi, 0];
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (this.rows[mid * COLUMNS] <= clamped) lo = mid;
      else hi = mid;
    }
    const t0 = this.rows[lo * COLUMNS];
    const t1 = this.rows[hi * COLUMNS];
    const frac = t1 > t0 ? (clamped - t0) / (t1 - t0) : 0;
    return [lo, hi, frac];
  }

  private value(row: number, col: number): number {
    return this.rows[row * COLUMNS + col];
  }

  sample(t: number): Sample {
    const [lo, hi, frac] = this.bracket(t);
    const mix = (col: number): number => {
      const a = this.value(lo, col);
      const b = this.value(hi, col);
      return Number.isFinite(a) && Number.isFinite(b) ? a + (b - a) * frac : a;
    };
    const qpos = new Float64Array(QPOS);
    for (let i = 0; i < QPOS; i++) qpos[i] = mix(1 + i);
    // The two free joints carry quaternions; a linear mix needs normalising.
    for (const base of [LEAD_QUAT, FOLLOW_QUAT]) {
      const w = qpos[base];
      const x = qpos[base + 1];
      const y = qpos[base + 2];
      const z = qpos[base + 3];
      const len = Math.hypot(w, x, y, z) || 1;
      qpos[base] = w / len;
      qpos[base + 1] = x / len;
      qpos[base + 2] = y / len;
      qpos[base + 3] = z / len;
    }
    const tel = (name: (typeof TELEMETRY_NAMES)[number]): number =>
      mix(1 + QPOS + TELEMETRY_NAMES.indexOf(name));
    return {
      time: mix(0),
      qpos,
      slider: mix(SLIDER),
      leadSpeed: tel('lead_speed'),
      followSpeed: tel('follow_speed'),
      progressLead: tel('progress_lead'),
      progressFollow: tel('progress_follow'),
      lateralLead: tel('lateral_lead'),
      lateralFollow: tel('lateral_follow'),
      running: t <= this.endTime,
    };
  }

  /** Slider position (m) sampled every `stride` ticks, for the trace chart. */
  sliderSeries(stride = 4): Array<[number, number]> {
    const out: Array<[number, number]> = [];
    for (let i = 0; i < this.ticks; i += stride) {
      out.push([this.rows[i * COLUMNS], this.rows[i * COLUMNS + SLIDER]]);
    }
    const last = this.ticks - 1;
    out.push([this.rows[last * COLUMNS], this.rows[last * COLUMNS + SLIDER]]);
    return out;
  }
}
