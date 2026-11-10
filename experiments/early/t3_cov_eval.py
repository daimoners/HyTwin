"""Valutazione prova copertura (rete grande). Riferimento = h2val15 (impostazioni attuali).
30 giorni: 5 simulazioni (seed 4000-4004). Giornate singole: 30 (seed 2000-2029). Costo = rete + DR (0,20 €/kWh)."""
import sys, json, numpy as np
from multiprocessing import Pool
REF = "h2val15"; VARS = sys.argv[1:] or ["soc", "ep10", "ep10g"]
PATH = {REF: "output/t3_reward"} | {v: "output/t3_copertura" for v in VARS}
POL = ["classico"] + [f"{n}_s{s}" for n in [REF] + VARS for s in (0, 1)]

def episodes(env, model, seeds, steps):
    from hytwin.control.network_controller import NetworkClassicalController as C
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed); h0 = env._total_h2(); ctrl = C.from_network(env._twin, soc_target=0.5); prev = None; decode = env._decode
        day = np.zeros((steps // 144, 3))      # costo, CO2, unmet per giorno
        for k in range(steps):
            if model is None:
                dec = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=dec: d; a = np.zeros(env.action_space.shape, np.float32)
            else:
                a = model.predict(obs, deterministic=True)[0]
            obs, _, _, _, info = env.step(a); env._decode = decode
            ns = prev = info["network_state"]
            day[k // 144] += (ns.total_cost_eur_step + env._dr_shed_kw() / 6 * 0.2, ns.total_co2_kg_step, ns.unmet_demand_kw / 6)
        rows.append({"day": day.tolist(), "dh2": env._total_h2() - h0})
    return rows

def run(pol):
    from stable_baselines3 import PPO
    from hytwin.simulation.scenario import Scenario
    from hytwin.rl.network_environment import NetworkH2GridEnv
    topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
    name = pol.rsplit("_s", 1)[0]
    model = PPO.load(f"{PATH[name]}/{pol}/model.zip", device="cpu") if pol != "classico" else None
    return pol, {"30g": episodes(NetworkH2GridEnv(topo, episode_steps=30 * 144), model, range(4000, 4005), 30 * 144),
                 "1g": episodes(NetworkH2GridEnv(topo), model, range(2000, 2030), 144)}

if __name__ == "__main__":
    with Pool(5) as p:
        res = dict(p.map(run, POL))
    json.dump(res, open("output/t3_copertura/eval.json", "w"))
    tot = lambda pol, t, j: np.array([np.sum(np.array(r["day"])[:, j]) for r in res[pol][t]])
    dh2 = lambda pol, t: np.array([r["dh2"] for r in res[pol][t]])
    se = lambda x: x.std() / np.sqrt(len(x))
    for t, lab in (("30g", "30 GIORNI (5 simulazioni)"), ("1g", "GIORNATE SINGOLE (30)")):
        print(f"\n===== {lab} =====")
        print(f"{'politica':11s} {'costo €':>9s} {'CO2 kg':>9s} {'unmet kWh':>9s} {'ΔH2 kg':>7s}")
        for pol in POL:
            print(f"{pol:11s} {tot(pol,t,0).mean():9.0f} {tot(pol,t,1).mean():9.0f} {tot(pol,t,2).mean():9.0f} {dh2(pol,t).mean():7.0f}")
        cl = {j: tot("classico", t, j) for j in range(3)}
        for v in [REF] + VARS:
            m = {j: np.mean([tot(f"{v}_s{s}", t, j) for s in (0, 1)], axis=0) for j in range(3)}
            d = m[0] - cl[0]
            print(f"  {v:7s} vs classico: costo {d.mean():+8.0f} ± {se(d):5.0f} € ({100*d.mean()/cl[0].mean():+.1f}%), CO2 {(m[1]-cl[1]).mean():+8.0f} ± {se(m[1]-cl[1]):5.0f} kg, unmet {(m[2]-cl[2]).mean():+6.0f} kWh")
        for v in VARS:
            for j, nm in ((0, "costo"), (1, "CO2")):
                dd = np.mean([tot(f"{v}_s{s}", t, j) for s in (0, 1)], axis=0) - np.mean([tot(f"{REF}_s{s}", t, j) for s in (0, 1)], axis=0)
                per_seed = [round(float((tot(f"{v}_s{s}", t, j) - np.mean([tot(f"{REF}_s{r}", t, j) for r in (0, 1)], axis=0)).mean())) for s in (0, 1)]
                print(f"  {v:7s} - {REF} {nm:5s}: {dd.mean():+8.0f} ± {se(dd):5.0f}  migliore in {np.mean(dd < 0):.0%} delle simulazioni | per seed di addestramento: {per_seed}")
