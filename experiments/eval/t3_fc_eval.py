"""Punto 3, passo 4: previsioni per sito (rete grande, 4 seed). nuovi = attuale (output/t3_ref), noisy / perfect = output/t3_fc.
30 giorni: 5 simulazioni (seed 4000-4004). Giornate singole: 30 (seed 2000-2029). Costo = rete + DR (0,20 €/kWh)."""
import json, numpy as np
from multiprocessing import Pool
OUT = "output/t3_fc"; ARMS = ["nuovi", "noisy", "perfect"]; SEEDS = range(4)
DIR = {"nuovi": "output/t3_ref", "noisy": OUT, "perfect": OUT}
POL = ["classico"] + [f"{a}_s{s}" for a in ARMS for s in SEEDS]
COLS = ["costo €", "CO2 kg", "unmet kWh", "curt kWh"]

def episodes(env, model, seeds, steps):
    from hytwin.control.network_controller import NetworkClassicalController as C
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed); h0 = env._total_h2(); ctrl = C.from_network(env._twin, soc_target=0.5); prev = None; decode = env._decode
        tot = np.zeros(4)
        for k in range(steps):
            if model is None:
                dec = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=dec: d; a = np.zeros(env.action_space.shape, np.float32)
            else:
                a = model.predict(obs, deterministic=True)[0]
            obs, _, _, _, info = env.step(a); env._decode = decode
            ns = prev = info["network_state"]
            tot += (ns.total_cost_eur_step + env._dr_shed_kw() / 6 * 0.2, ns.total_co2_kg_step, ns.unmet_demand_kw / 6, ns.total_curtailed_kw / 6)
        rows.append(list(tot) + [env._total_h2() - h0])
    return rows

def run(pol):
    from stable_baselines3 import PPO
    from hytwin.simulation.scenario import Scenario
    from hytwin.rl.network_environment import NetworkH2GridEnv
    topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
    arm = pol.rsplit("_s", 1)[0]
    fc = arm if arm in ("noisy", "perfect") else "none"
    model = PPO.load(f"{DIR[arm]}/{pol}/model.zip", device="cpu") if pol != "classico" else None
    return pol, {"30g": episodes(NetworkH2GridEnv(topo, episode_steps=30 * 144, forecast=fc), model, range(4000, 4005), 30 * 144),
                 "1g": episodes(NetworkH2GridEnv(topo, forecast=fc), model, range(2000, 2030), 144)}

if __name__ == "__main__":
    with Pool(len(POL)) as p:
        res = {k: {t: np.array(v) for t, v in d.items()} for k, d in p.map(run, POL)}
    json.dump({k: {t: v.tolist() for t, v in d.items()} for k, d in res.items()}, open(f"{OUT}/eval.json", "w"))
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    for t, lab in (("30g", "30 GIORNI (5 simulazioni)"), ("1g", "GIORNATE SINGOLE (30)")):
        print(f"\n===== {lab} =====")
        print(f"{'politica':11s}" + "".join(f"{c:>11s}" for c in COLS + ["ΔH2 kg", "corr15 €"]))
        corr = lambda pol: res[pol][t][:, 0] - 1.5 * res[pol][t][:, 4]
        val = lambda pol, j: res[pol][t][:, j] if j >= 0 else corr(pol)
        for pol in POL:
            print(f"{pol:11s}" + "".join(f"{x:11.0f}" for x in res[pol][t].mean(0)) + f"{corr(pol).mean():11.0f}")
        arm = lambda a, j: np.mean([val(f"{a}_s{s}", j) for s in SEEDS], axis=0)
        for a in ARMS:
            d = arm(a, 0) - res["classico"][t][:, 0]; dc = arm(a, -1) - corr("classico")
            print(f"  {a:7s} vs classico: costo {d.mean():+8.0f} ± {se(d):5.0f} € ({100*d.mean()/res['classico'][t][:,0].mean():+.1f}%), corr15 {100*dc.mean()/corr('classico').mean():+.1f}%")
        for a in ("noisy", "perfect"):
            for j, nm in ((0, "costo"), (-1, "corr15"), (1, "CO2"), (2, "unmet"), (3, "curt")):
                dd = arm(a, j) - arm("nuovi", j)
                seeds_a = [float(val(f"{a}_s{s}", j).mean()) for s in SEEDS]; seeds_n = [float(val(f"nuovi_s{s}", j).mean()) for s in SEEDS]
                print(f"  {a:7s} - nuovi {nm:6s}: {dd.mean():+9.0f} ± {se(dd):6.0f} ({100*dd.mean()/abs(arm('nuovi', j).mean()):+.1f}%)  migliore in {np.mean(dd < 0):.0%} | seed {a}: {[round(x) for x in seeds_a]} | seed nuovi: {[round(x) for x in seeds_n]}")
