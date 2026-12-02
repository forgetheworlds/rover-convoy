"""NumPy reference draws for the browser's PCG64 port.

Writes tests/out/rng-python.json: for each seed, the SeedSequence pool, the
PCG64 state after seeding, 1000 uniform doubles and 12000 standard-normal
draws (the scenario draws 6 + 2 + 2 normals per control tick). Values are
written as hex float strings so the comparison is exact.

Usage: ../.venv/bin/python tests/rng_reference.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SEEDS = [int(s) for s in (sys.argv[1:] or ["1071", "1091", "1111", "5", "0", "4294967296"])]
UNIFORMS = 1000
NORMALS = 12000


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for seed in SEEDS:
        seq = np.random.SeedSequence(seed)
        rng = np.random.Generator(np.random.PCG64(seq))
        state = rng.bit_generator.state["state"]
        uniforms = rng.random(UNIFORMS)
        normals = rng.normal(0.0, 0.022, NORMALS)
        rows.append({
            "seed": seed,
            "pool": [int(v) for v in seq.pool],
            "state": str(int(state["state"])),
            "inc": str(int(state["inc"])),
            "uniforms": [float(v).hex() for v in uniforms],
            "normals": [float(v).hex() for v in normals],
        })
        print(f"seed {seed}: pool {[int(v) for v in seq.pool]} first normals {normals[:3]}")
    with open(os.path.join(OUT, "rng-python.json"), "w") as f:
        json.dump({"numpy": np.__version__, "uniforms": UNIFORMS, "normals": NORMALS, "seeds": rows}, f)
    print("wrote", os.path.join(OUT, "rng-python.json"))


if __name__ == "__main__":
    main()
