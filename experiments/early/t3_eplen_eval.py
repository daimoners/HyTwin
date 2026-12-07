"""Valutazione prova durata episodi (env standard, SOC iniziale da config).
Test 7 giorni: 10 simulazioni da 1008 step, seed 3000-3009. Test 1 giorno: 30 giornate, seed 2000-2029.
Per ogni politica: reward, costo € (rete + DR a 0,20 €/kWh tagliato), CO2 kg, ΔH2 stoccato kg, costo corretto = costo - ΔH2 * 4 €/kg, reward per giorno."""
import json, sys, numpy as np
from multiprocessing import Pool
OUT = "output/t3_episodi"
POL = ["spento", "classico"] + [f"{c}_s{s}" for c in ("base", "A_7giorni", "B_soc") for s in (0, 1)]

def run(pol):
    from stable_baselines3 import PPO
    from hytwin.simulation.scenario import Scenario
    from hytwin.rl.network_environment import NetworkH2GridEnv
    from hytwin.control.network_controller import NetworkClassicalController
    topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
    model = PPO.load(f"{OUT}/{pol}/model.zip", device="cpu") if pol not in ("spento", "classico") else None
    res = {}
    for test, steps, seeds in (("7giorni", 1008, range(3000, 3010)), ("1giorno", 144, range(2000, 2030))):
        env = NetworkH2GridEnv(topo, episode_steps=steps); decode = env._decode
        rows = []
        for seed in seeds:
            obs, _ = env.reset(seed=seed); h0 = env._total_h2()
            ctrl = NetworkClassicalController.from_network(env._twin, soc_target=0.5); prev = None
            R = cost = co2 = dr = 0.0; rday = [0.0] * (steps // 144)
            for k in range(steps):
                if pol == "classico":
                    dec = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=dec: d
                a = model.predict(obs, deterministic=True)[0] if model else np.zeros(9, np.float32)
                obs, r, _, _, info = env.step(a); env._decode = decode
                prev = info["network_state"]; R += r; rday[k // 144] += r; cost += prev.total_cost_eur_step; co2 += prev.total_co2_kg_step
                dr += env._dr_shed_kw() * env._dt / 3600.0 * 0.20
            dh2 = env._total_h2() - h0
            rows.append({"reward": R, "cost": cost + dr, "dr_cost": dr, "co2": co2, "dh2": dh2, "cost_corr": cost + dr - 4.0 * dh2, "rday": rday})
        res[test] = rows
    return pol, res

if __name__ == "__main__":
    with Pool(8) as p:
        res = dict(p.map(run, POL))
    json.dump(res, open(f"{OUT}/eval.json", "w"))
    for test in ("7giorni", "1giorno"):
        print(f"\n== test {test} (medie per simulazione) ==")
        print(f"{'politica':12s} {'reward':>8s} {'costo €':>8s} {'di cui DR':>9s} {'CO2 kg':>8s} {'ΔH2 kg':>7s} {'costo corr.':>11s}")
        for pol in POL:
            m = {k: np.mean([r[k] for r in res[pol][test]]) for k in ("reward", "cost", "dr_cost", "co2", "dh2", "cost_corr")}
            print(f"{pol:12s} {m['reward']:8.1f} {m['cost']:8.0f} {m['dr_cost']:9.0f} {m['co2']:8.0f} {m['dh2']:7.0f} {m['cost_corr']:11.0f}")
        def avg(c, k):  # media dei 2 seed, per simulazione
            return np.mean([[r[k] for r in res[f"{c}_s{s}"][test]] for s in (0, 1)], axis=0)
        print("confronto appaiato (media 2 seed, ± err. std):")
        for c in ("A_7giorni", "B_soc"):
            for k in ("reward", "cost_corr"):
                d = avg(c, k) - avg("base", k)
                print(f"  {c} - base  {k:9s} {d.mean():8.1f} ± {d.std() / np.sqrt(len(d)):.1f}  (migliore in {np.mean(d > 0 if k == 'reward' else d < 0):.0%} dei casi)")
        for c in ("base", "A_7giorni", "B_soc"):
            d = avg(c, "cost_corr") - np.array([r["cost_corr"] for r in res["classico"][test]])
            print(f"  {c} - classico costo corr. {d.mean():8.1f} ± {d.std() / np.sqrt(len(d)):.1f}")
        if test == "7giorni":
            print("reward media per giorno (giorni 1..7):")
            for pol in ["classico", "base", "A_7giorni", "B_soc"]:
                runs = [r["rday"] for r in res[pol][test]] if pol == "classico" else [r["rday"] for s in (0, 1) for r in res[f"{pol}_s{s}"][test]]
                print(f"  {pol:10s}", np.round(np.mean(runs, axis=0), 1).tolist())
