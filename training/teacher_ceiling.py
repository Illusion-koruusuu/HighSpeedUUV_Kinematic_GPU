"""Teacher success ceiling on evaluate.py terrains. Usage: python -m training.teacher_ceiling N SEED0"""
import json, sys
from pathlib import Path
import numpy as np
from kinematic_uuv.env import KNOT_MPS, KinematicUUVEnv
from kinematic_uuv.teacher import teacher_action
from training.evaluate import _load_config, _environment_kwargs

config = _load_config(Path("output_model/seabed_bc_terminal_v2_gpu/ppo_kinematic.zip"))
n = int(sys.argv[1]); seed0 = int(sys.argv[2])
out = {"success":0,"collision":0,"timeout":0,"out_of_bounds":0,"episodes":0}
rows=[]
for i in range(n):
    seed = seed0 + i
    kw = _environment_kwargs(config, 1000)
    kw.update(use_dijkstra=True, build_teacher_path=True)
    env = KinematicUUVEnv(**kw)
    env.cruise_speed_override = 50.0 * KNOT_MPS
    try:
        obs,_ = env.reset(seed=seed)
        while True:
            obs,_,term,trunc,info = env.step(
                teacher_action(
                    env.teacher_observation(),
                    env.teacher_path_observation(),
                    sonar_range_max=env.sonar_range_max,
                )
            )
            if term or trunc: break
        kind = ("success" if info["reached"] else "collision" if info["collision"]
                else "out_of_bounds" if info["out_of_bounds"] else "timeout")
    except RuntimeError:
        kind = "scene_error"
    finally:
        env.close()
    if kind in out: out[kind]+=1
    out["episodes"]+=1
    rows.append((seed,kind,round(info.get("distance_to_goal",-1),1)))
print(json.dumps(out), flush=True)
print("failures:", [r for r in rows if r[1]!="success"], flush=True)
