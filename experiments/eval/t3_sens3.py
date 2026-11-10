"""Fuel cell, RL: potenza fisica e letta dai sensori step per step (5 giornate): quante accensioni/spegnimenti e
quanto la lettura segue lo step precedente."""
import sys, numpy as np
from hytwin.models import FuelCellModel
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.simulation.scenario import Scenario
from stable_baselines3 import PPO
topo = Scenario.from_yaml("config/italy_network_large.yaml").topology(); m = PPO.load(sys.argv[1], device="cpu")
env = NetworkH2GridEnv(topo, forecast="noisy"); P, F = [], []
for seed in range(2000, 2005):
    obs, _ = env.reset(seed=seed)
    for _ in range(144):
        obs, *_ = env.step(m.predict(obs, deterministic=True)[0])
        for gt in env._twin._sites.values():
            for nid, node in gt._nodes.items():
                if isinstance(node.model, FuelCellModel):
                    P.append(gt._sm.get(f"{nid}.power_kw", (None, 0))[1] or 0.0); F.append(node.state.fused_values.get("power_kw", 0.0))
n = sum(isinstance(nd.model, FuelCellModel) for gt in env._twin._sites.values() for nd in gt._nodes.values())
P = np.array(P).reshape(-1, n); F = np.array(F).reshape(-1, n)
on = P > 1
print("passi con FC accesa", f"{on.mean():.0%}", "| cambi acceso/spento per FC al giorno", f"{(np.diff(on, axis=0)).sum() / n / 5:.0f}")
print("quando FC spenta: lettura media", f"{F[~on].mean():.0f} kW", "| quando accesa: fisico", f"{P[on].mean():.0f}", "lettura", f"{F[on].mean():.0f}")
print("correlazione lettura con fisico stesso step", f"{np.corrcoef(F[1:].ravel(), P[1:].ravel())[0,1]:.2f}", "| con fisico step precedente", f"{np.corrcoef(F[1:].ravel(), P[:-1].ravel())[0,1]:.2f}")
