"""Export what the browser build needs from the pinned Python sources.

  models/convoy.xml                 the repository's model, copied unchanged
  models/python-compiled.json       every numeric array of the compiled model, before and after
                                    reset() applies each field scenario (crest, figure-eight; forward, reverse)
  models/actors.json                the two PPO actors: input index lists and Linear weights, float32
  models/routes-python.json         Route.s/xy/yaw/curvature/finish for both field courses (float64)

The browser compiles the XML itself and applies the scenario overrides with its own port of
reset(); the parity test then compares the two models array by array.

Usage: ../.venv/bin/python tools/export_model.py --repo ../.. --out models
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import sys

import numpy as np


def pack(a) -> dict:
    a = np.ascontiguousarray(a)
    return {"dtype": str(a.dtype), "shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode("ascii")}


def model_arrays(model) -> dict:
    """Every numeric array attribute of MjModel, except names, paths and textures."""
    out = {}
    for name in dir(model):
        if name.startswith("_") or name in ("names", "paths", "tex_data", "light_mode") or name.startswith("mj"):
            continue
        try:
            v = getattr(model, name)
        except Exception:
            continue
        if isinstance(v, np.ndarray) and v.dtype.kind in "fiu" and v.size <= 200_000 and v.size > 0:
            out[name] = pack(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    out = os.path.abspath(args.out)
    sys.path.insert(0, os.path.join(repo, "src"))
    os.makedirs(out, exist_ok=True)

    import mujoco
    import torch
    from stable_baselines3 import PPO
    from config import FIELD, XML
    from field_pair import FieldPairEnv
    from routes import Route

    # 1. the model file, unchanged
    shutil.copyfile(XML, os.path.join(out, "convoy.xml"))
    xml_sha = hashlib.sha256(open(XML, "rb").read()).hexdigest()

    # 2. compiled arrays
    compiled = {"base": model_arrays(mujoco.MjModel.from_xml_path(str(XML)))}
    for scenario in FIELD:
        course = "figure-eight" if scenario.figure8 else "crest"
        for direction in ("forward", "reverse"):
            env = FieldPairEnv(scenario, reverse=direction == "reverse", control_hz=10, profile=True,
                               observation="pose-only", direction_input=True)
            env.reset(seed=1071)
            compiled[f"{course}-{direction}"] = model_arrays(env.unwrapped.model)
            env.close()
    compiled["versions"] = {"mujoco": mujoco.__version__, "numpy": np.__version__, "python": sys.version.split()[0],
                            "convoy.xml.sha256": xml_sha}
    with open(os.path.join(out, "python-compiled.json"), "w") as f:
        json.dump(compiled, f, separators=(",", ":"))
    print("python-compiled.json:", ", ".join(f"{k} ({len(v)} arrays)" if isinstance(v, dict) else k for k, v in compiled.items()))

    # 3. the actors
    policy = PPO.load(os.path.join(repo, "assets", "pose-only-policy.zip"), device="cpu")
    ex = policy.policy.mlp_extractor
    actors = {}
    for role in ("leader", "follower"):
        net = getattr(ex, role)
        actors[role] = {
            "inputs": getattr(ex, f"{role}_inputs").tolist(),
            "layers": [{"weight": pack(l.weight.detach().numpy()), "bias": pack(l.bias.detach().numpy())}
                       for l in net if isinstance(l, torch.nn.Linear)],
        }
        actors[role]["parameters"] = int(sum(p.numel() for p in net.parameters()))
    actors["observation_size"] = int(policy.observation_space.shape[0])
    actors["action_size"] = int(policy.action_space.shape[0])
    actors["source"] = "assets/pose-only-policy.zip (stable-baselines3 PPO, FieldPairPolicy, pose-only, direction_input)"
    with open(os.path.join(out, "actors.json"), "w") as f:
        json.dump(actors, f, separators=(",", ":"))
    print("actors.json:", {r: (len(actors[r]["inputs"]), actors[r]["parameters"]) for r in ("leader", "follower")})

    # 4. the routes
    routes = {}
    for scenario in FIELD:
        r = Route(scenario)
        routes["figure-eight" if scenario.figure8 else "crest"] = {
            "s": pack(r.s), "xy": pack(r.xy), "yaw": pack(r.yaw), "curvature": pack(r.curvature),
            "finish": float(r.finish), "span": float(r.span), "figure8": bool(r.figure8),
            "scenario": scenario.__dict__,
        }
    with open(os.path.join(out, "routes-python.json"), "w") as f:
        json.dump(routes, f, separators=(",", ":"))
    print("routes-python.json:", {k: v["s"]["shape"] for k, v in routes.items()})
    print("wrote", out)


if __name__ == "__main__":
    main()
