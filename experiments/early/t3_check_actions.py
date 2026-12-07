"""Verifica fix 'spazio azioni': quante azioni PPO campiona fuori da [0,1] (e vengono tagliate)."""
import glob
import numpy as np, torch
from stable_baselines3 import PPO
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv

topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
env = NetworkH2GridEnv(topo)

def obs_set(n_days=10):
    obs = []
    for seed in range(2000, 2000 + n_days):
        o, _ = env.reset(seed=seed)
        for _ in range(144):
            obs.append(o); o, *_ = env.step(np.full(9, -1.0, dtype=np.float32))   # -1 = spento nel nuovo spazio
    return np.array(obs, dtype=np.float32)

O = obs_set()
def stats(name, model):
    with torch.no_grad():
        d = model.policy.get_distribution(torch.as_tensor(O))
        mu = d.distribution.mean.numpy(); std = d.distribution.stddev.numpy()
        s = d.sample().numpy()
    L, H = float(model.action_space.low.min()), float(model.action_space.high.max())
    lo, hi = (s < L).mean(), (s > H).mean()
    det = np.clip(mu, L, H)
    print(f"{name:12s} sotto {lo:5.1%} sopra {hi:5.1%} tagliati {lo+hi:5.1%} | std media {std.mean():.2f} | "
          f"azione det. al minimo {np.mean(det == L):5.1%} al massimo {np.mean(det == H):5.1%} | media mu EL/FC/DR "
          f"{mu[:, 0::3].mean():+.2f} {mu[:, 1::3].mean():+.2f} {mu[:, 2::3].mean():+.2f}")

stats("non addestr.", PPO("MlpPolicy", env, seed=0, device="cpu"))
for p in sorted(glob.glob("output/t3_scala/C_*/model.zip") + glob.glob("output/t3_azioni/*/model.zip")):
    stats(p.split("/")[-2], PPO.load(p, device="cpu"))
