"""Per-control-tick run traces: what each row holds and how it is stored.

One row per control tick, at the control rate of the run (10 Hz for the field
suite). Row 0 is the state right after reset; row k is the state after the k-th
control step together with the action that produced it. Every value is float32.

Frames. The 37 `qpos` columns are the MuJoCo joint positions in the world frame,
named by body (`lead_*` and `follow_*` are the two rover bodies of convoy.xml).
The telemetry columns are what the controller saw and commanded, in the
direction-of-travel frame that environment.py builds: in a reverse run the
travel-frame leader is the `follow` body and the map is rotated, so `_lead_*`
telemetry belongs to `follow_*` qpos and vice versa.

Storage: one gzipped JSON document per run,
`{"header": {...}, "columns": [...], "dtype": "float32", "shape": [ticks, columns],
"data": base64 of the little-endian float32 rows}`.
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import numpy as np

QPOS_NAMES = (
    ['lead_x', 'lead_y', 'lead_z', 'lead_qw', 'lead_qx', 'lead_qy', 'lead_qz',
     'cargo_yaw', 'cargo_pitch', 'slider',
     'lead_front_left_steer', 'lead_front_left_spin', 'lead_left_bogie_pitch',
     'lead_middle_left_spin', 'lead_rear_left_spin',
     'lead_front_right_steer', 'lead_front_right_spin', 'lead_right_bogie_pitch',
     'lead_middle_right_spin', 'lead_rear_right_spin',
     'follow_x', 'follow_y', 'follow_z', 'follow_qw', 'follow_qx', 'follow_qy', 'follow_qz',
     'follow_front_left_steer', 'follow_front_left_spin', 'follow_left_bogie_pitch',
     'follow_middle_left_spin', 'follow_rear_left_spin',
     'follow_front_right_steer', 'follow_front_right_spin', 'follow_right_bogie_pitch',
     'follow_middle_right_spin', 'follow_rear_right_spin']
)
TELEMETRY_NAMES = (
    ['lead_speed', 'follow_speed',                                  # world-frame forward speed of each body, m/s
     'cmd_lead_speed', 'cmd_lead_steer', 'cmd_follow_speed', 'cmd_follow_steer',  # applied commands after slew, m/s and rad
     'progress_lead', 'progress_follow', 'lateral_lead', 'lateral_follow',        # route station (m) and cross-track (m), travel frame
     'slider_velocity',                                              # m/s
     'step_ms',                                                      # controller time for this tick
     'lead_ok', 'follow_ok',                                         # D-MPC solver status; NaN when there is no solver
     'action_lead_speed', 'action_lead_steer', 'action_follow_speed', 'action_follow_steer']  # controller output before clipping
)
COLUMNS = ['t', *QPOS_NAMES, *TELEMETRY_NAMES]
assert len(COLUMNS) == 56, len(COLUMNS)


def body_speeds(env):
    """Forward speed of the `lead` and `follow` bodies in their own frames, world yaw."""
    d = env.data
    out = []
    for qadr, vadr in zip(env.free_qpos, env.free_qvel):
        w, x, y, z = d.qpos[qadr + 3:qadr + 7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y ** 2 + z ** 2))
        vx, vy = d.qvel[vadr], d.qvel[vadr + 1]
        out.append(np.cos(yaw) * vx + np.sin(yaw) * vy)
    return out


def tick(env, action, mpc, info, step_ms):
    """One trace row for the current state of `env` (a CargoConvoy)."""
    commands = env.commands.reshape(2, 2)
    ok = mpc.last_ok if mpc is not None else (np.nan, np.nan)
    if action is None:
        action = [np.nan] * 4
    return [
        env.ticks * env.control_dt, *env.data.qpos.tolist(), *body_speeds(env),
        commands[0, 0], commands[0, 1], commands[1, 0], commands[1, 1],
        float(info['progress'][0]), float(info['progress'][1]),
        float(info['lateral'][0]), float(info['lateral'][1]),
        float(info['slide_speed']), step_ms, float(ok[0]), float(ok[1]),
        *np.asarray(action, dtype=float).tolist(),
    ]


def save(path, header, rows, columns=COLUMNS):
    """Write one trace file."""
    path = Path(path)
    data = np.ascontiguousarray(np.asarray(rows, dtype='<f4'))
    assert data.shape[1] == len(columns), (data.shape, len(columns))
    document = {
        'header': header,
        'columns': list(columns),
        'dtype': 'float32',
        'shape': [int(data.shape[0]), int(data.shape[1])],
        'data': base64.b64encode(data.tobytes()).decode('ascii'),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=9) as f:
        json.dump(document, f, separators=(',', ':'), sort_keys=False)
    return path


def load(path):
    """Read one trace file: (header, float32 array of shape [ticks, columns], column names)."""
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        document = json.load(f)
    rows = np.frombuffer(base64.b64decode(document['data']), dtype='<f4').reshape(document['shape'])
    return document['header'], rows, document['columns']


def run_name(controller, direction, scenario, seed):
    course = 'figure-eight' if scenario.figure8 else 'crest'
    return f"{controller}-{direction}-{course}-s{seed}"
