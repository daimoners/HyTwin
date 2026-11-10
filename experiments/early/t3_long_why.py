"""Perché l'RL peggiora su 30 giorni (rete grande). Per ogni politica: 3 simulazioni da 30 giorni (seed 4000-4002)
+ 30 giornate singole (seed 2000-2029, come in addestramento). Registra SOC per sito, EL/FC/DR per sito, costi, osservazioni."""
import numpy as np, pickle
from multiprocessing import Pool
OUT = "output/t3_reward"; POL = ["classico", "base_s0", "h2val15_s0", "h2val15_s1"]

def episode(env, model, ctrl_cls, seed, steps):
    obs, _ = env.reset(seed=seed); decode = env._decode
    ctrl = ctrl_cls.from_network(env._twin, soc_target=0.5); prev = None
    rec = {k: [] for k in ("obs", "soc", "el", "fc", "dr", "grid", "drc", "price", "imp", "exp")}
    for _ in range(steps):
        if model is None:
            dec = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=dec: d
            a = np.zeros(env.action_space.shape, np.float32)
        else:
            a = model.predict(obs, deterministic=True)[0]
        rec["obs"].append(obs.copy())
        obs, _, _, _, info = env.step(a); env._decode = decode
        ns = prev = info["network_state"]; nodes = [ns.nodes[s] for s in env.site_ids]
        rec["soc"].append([n.h2_soc for n in nodes]); rec["el"].append([n.electrolyzer_kw for n in nodes]); rec["fc"].append([n.fuel_cell_kw for n in nodes])
        rec["dr"].append([sum(env._twin.site(s).nodes[l].model.state.values.get("dr_shed_kw", 0.0) for l in env._load_ids[s]) for s in env.site_ids])
        rec["grid"].append(ns.total_cost_eur_step); rec["drc"].append(env._dr_shed_kw() / 6 * 0.2)
        rec["imp"].append([n.grid_import_kw for n in nodes]); rec["exp"].append([n.grid_export_kw for n in nodes])
    return {k: np.array(v) for k, v in rec.items()}

def run(pol):
    from stable_baselines3 import PPO
    from hytwin.simulation.scenario import Scenario
    from hytwin.rl.network_environment import NetworkH2GridEnv
    from hytwin.control.network_controller import NetworkClassicalController as C
    topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
    model = PPO.load(f"{OUT}/{pol}/model.zip", device="cpu") if pol != "classico" else None
    long_env = NetworkH2GridEnv(topo, episode_steps=30 * 144); day_env = NetworkH2GridEnv(topo)
    longs = [episode(long_env, model, C, s, 30 * 144) for s in range(4000, 4003)]
    days = [episode(day_env, model, C, s, 144) for s in range(2000, 2030)]
    return pol, (longs, days, long_env.site_ids)

if __name__ == "__main__":
    with Pool(len(POL)) as p:
        res = dict(p.map(run, POL))
    pickle.dump(res, open(f"{OUT}/long_why.pkl", "wb"))
    sites = res["classico"][2]
    print("siti:", sites)
    for pol in POL:
        longs, days, _ = res[pol]
        soc = np.mean([L["soc"] for L in longs], axis=0)               # (4320, 7)
        print(f"\n== {pol} ==")
        print("  SOC per sito a fine giorno 1/5/10/20/30:")
        for j, s in enumerate(sites):
            print(f"    {s:9s}", [round(float(soc[144 * d - 1, j]), 2) for d in (1, 5, 10, 20, 30)],
                  f" min/max nei giorni singoli {np.min([D['soc'][:, j].min() for D in days]):.2f}/{np.max([D['soc'][:, j].max() for D in days]):.2f}")
        for name in ("el", "fc", "dr"):
            first = np.mean([L[name][:5 * 144].mean(0) for L in longs], axis=0); last = np.mean([L[name][-10 * 144:].mean(0) for L in longs], axis=0)
            print(f"  {name.upper()} kW medi per sito, giorni 1-5 -> 21-30:", [f"{a:.0f}->{b:.0f}" for a, b in zip(first, last)])
        g = np.mean([(L["grid"] + L["drc"]).reshape(30, 144).sum(1) for L in longs], axis=0)
        print("  costo giornaliero (rete+DR) giorni 1-5 / 11-15 / 21-25 / 26-30:", [round(float(g[a:a + 5].mean())) for a in (0, 10, 20, 25)])
        if pol != "classico":
            ref = np.concatenate([D["obs"] for D in days]); lo, hi = np.percentile(ref, 1, axis=0), np.percentile(ref, 99, axis=0)
            late = np.concatenate([L["obs"][-10 * 144:] for L in longs])
            out = ((late < lo - 1e-6) | (late > hi + 1e-6)).mean(0)
            names = [f"{s}:{f}" for s in sites for f in ("soc", "load", "ren", "price", "grid", "fc", "el", "net")] + ["t1", "t2"] + [f"fc{i}" for i in range(6)]
            top = np.argsort(-out)[:8]
            print("  osservazioni dei giorni 21-30 fuori dall'intervallo 1-99% delle giornate singole (top 8):", [f"{names[i]} {out[i]:.0%}" for i in top])
            print(f"  step con almeno una osservazione fuori: {((late < lo - 1e-6) | (late > hi + 1e-6)).any(1).mean():.0%}")
