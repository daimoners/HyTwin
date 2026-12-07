"""Prova minima di ogni variante nuova: addestramento minuscolo + 1 giornata di valutazione."""
import sys, os, glob, numpy as np
sys.argv = ["night.py", "train"] + sys.argv[1:]
import night
p = night.args(); out = p["out"]
night.train(p)
from stable_baselines3 import PPO, SAC
from hytwin.simulation.scenario import Scenario
topo = Scenario.from_yaml(night.CFG[p["net"]]).topology()
path = sorted(glob.glob(f"{out}/ckpt_*.zip"))[0]
m = (SAC if p["algo"] == "sac" else PPO).load(path, device="cpu")
rf = path.replace("ckpt_", "obsrms_").replace(".zip", ".npz")
rms = dict(np.load(rf)) if os.path.exists(rf) else None
r = night.episodes(night.env_class(p)(topo), m, [2000], 144, False, rms, p["scen"])
print("OK", os.path.basename(out), "rms" if rms is not None else "", [round(x) for x in r[0]])
