"""Task 3 - valutazione A_base / B_norm / C_rit vs spento e classico su 30 giornate casuali (seed 2000-2029)."""
import sys, glob, os, json
import numpy as np
from stable_baselines3 import PPO
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.control.network_controller import NetworkClassicalController

OUT = sys.argv[1] if len(sys.argv) > 1 else "output/t3_scala"
TAG = sys.argv[2] if len(sys.argv) > 2 else "30giorni"
topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
env = NetworkH2GridEnv(topo); decode = env._decode; rc = env._rc
SEEDS = range(2000, 2030)
EUR = ("cost", "storage", "demand_response")          # termini in euro (divisi per ref_cost)

def to01(m, a):
    """Azioni dei modelli [-1, 1] riportate a [0, 1] per _decode (i modelli vecchi sono gia' in [0, 1])."""
    return (np.asarray(a) + 1) / 2 if m.action_space.low.min() < 0 else a

def run(policy):
    days = []
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        ctrl = NetworkClassicalController.from_network(env._twin, soc_target=0.5)
        h0 = env._total_h2(); prev = None
        k = dict(R_base=0.0, R_rit=0.0, eur=0.0, co2=0.0, unmet=0.0, curt=0.0, el=0.0, fc=0.0, shed=0.0)
        for _ in range(144):
            a = policy(obs, prev, ctrl)
            dec = a if isinstance(a, dict) else decode(np.asarray(a, dtype=np.float32))
            env._decode = lambda _x, d=dec: d
            obs, r, *_, info = env.step(np.zeros(9, dtype=np.float32))
            env._decode = decode
            prev = info["network_state"]; t = info["reward_terms"]
            k["R_base"] += r
            k["R_rit"] += sum(v * (rc.ref_cost_eur_step / 13 if n in EUR else rc.ref_co2_kg_step / 25 if n == "co2" else 1) for n, v in t.items())
            k["eur"] += prev.total_cost_eur_step; k["co2"] += prev.total_co2_kg_step
            k["unmet"] += prev.unmet_demand_kw / 6; k["curt"] += prev.total_curtailed_kw / 6
            k["shed"] += env._dr_shed_kw() / 6
            for n in prev.nodes.values():
                k["fc"] += n.fuel_cell_kw / 6; k["el"] += n.electrolyzer_kw / 6
        k["dh2"] = env._total_h2() - h0
        k["eco"] = k["eur"] + rc.dr_cost_eur_per_kwh * k["shed"] - rc.h2_value_eur_per_kg * k["dh2"]
        days.append(k)
    return days

POL = {"spento": lambda o, p, c: np.zeros(9), "classico": lambda o, p, c: c.compute_actions(p, env._ts)}
for path in sorted(glob.glob(f"{OUT}/*/model.zip") + sys.argv[3:]):
    m = PPO.load(path, device="cpu"); POL[path.split("/")[-2]] = lambda o, p, c, m=m: to01(m, m.predict(o, deterministic=True)[0])

res = {name: run(pol) for name, pol in POL.items()}
json.dump(res, open(f"{OUT}/eval_{TAG}.json", "w"))
cols = ["R_base", "R_rit", "eco", "eur", "co2", "unmet", "curt", "el", "fc", "shed", "dh2"]
print(f"{'politica':12s}" + "".join(f"{c:>9s}" for c in cols) + f"{'eco-cl':>9s}{'±se':>7s}")
cl = np.array([d["eco"] for d in res["classico"]])
for name, days in res.items():
    m = {c: np.mean([d[c] for d in days]) for c in cols}
    diff = np.array([d["eco"] for d in days]) - cl
    print(f"{name:12s}" + "".join(f"{m[c]:9.1f}" for c in cols) + f"{diff.mean():9.1f}{diff.std(ddof=1)/np.sqrt(len(diff)):7.1f}")
