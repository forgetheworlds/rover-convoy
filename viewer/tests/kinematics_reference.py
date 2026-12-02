"""Python reference for tests/kinematics_parity.mjs.

Reads qpos rows from a recorded trace, sets them on the pinned model (MuJoCo
3.5.0, the version the runs used) and writes each geom's world position after
mj_kinematics. The browser build does the same with the npm package's
WebAssembly build (4.0.1) and the two are compared.

    ../.venv/bin/python tests/kinematics_reference.py
"""

import base64
import gzip
import json
import os
from pathlib import Path

import mujoco
import numpy as np

here = Path(__file__).resolve().parent
root = here.parent
out = here / "out"
out.mkdir(exist_ok=True)

trace = root.parent / "results" / "field-rerun" / "traces" / "learned-forward-crest-s71.json.gz"
raw = json.loads(gzip.open(trace).read())
rows = np.frombuffer(base64.b64decode(raw["data"]), dtype=np.float32).reshape(raw["shape"])

model = mujoco.MjModel.from_xml_path(str(root / "models" / "convoy.xml"))
data = mujoco.MjData(model)

samples = []
for tick in (0, 300, 600, 900):
    data.qpos[:] = rows[tick, 1:1 + 37]
    mujoco.mj_kinematics(model, data)
    samples.append(
        {
            "tick": tick,
            "t": round(float(rows[tick, 0]), 3),
            "qpos": [float(v) for v in rows[tick, 1:1 + 37]],
            "geom_xpos": [float(v) for v in data.geom_xpos.ravel()],
        }
    )

document = {
    "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__, "python": os.sys.version.split()[0]},
    "ngeom": int(model.ngeom),
    "trace": trace.name,
    "samples": samples,
}
(out / "kinematics-python.json").write_text(json.dumps(document))
print(f"wrote {len(samples)} samples, {model.ngeom} geoms, mujoco {mujoco.__version__}")
