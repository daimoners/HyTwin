"""Valutazione varianti della reward sulla rete grande. Uso: python t3_rw_eval.py NOME1 NOME2 ...  (cartelle output/t3_reward/NOME_s0, _s1)
30 giornate (seed 2000-2029), modello finale. KPI indipendenti dai pesi: costo rete, costo DR (0,20 €/kWh), ΔH2,
costo corretto = rete + DR - ΔH2 * 1,5 €/kg (valore misurato dell'H2 usato dalle FC; anche con 4 €/kg), CO2, unmet, curtailment, energia EL/FC/DR."""
import json, sys, numpy as np
from multiprocessing import Pool
OUT = "output/t3_reward"; NAMES = sys.argv[1:]
POL = ["classico"] + [f"{n}_s{s}" for n in NAMES for s in (0, 1)]

def run(pol):
    from stable_baselines3 import PPO
    from hytwin.simulation.scenario import Scenario
    from hytwin.rl.network_environment import NetworkH2GridEnv
    from hytwin.control.network_controller import NetworkClassicalController
    env = NetworkH2GridEnv(Scenario.from_yaml("config/italy_network_large.yaml").topology()); decode = env._decode
    model = PPO.load(f"{OUT}/{pol}/model.zip", device="cpu") if pol != "classico" else None
    rows = []
    for seed in range(2000, 2030):
        obs, _ = env.reset(seed=seed); h0 = env._total_h2()
        ctrl = NetworkClassicalController.from_network(env._twin, soc_target=0.5); prev = None
        k = dict.fromkeys(("grid", "dr", "co2", "unmet", "curt", "el", "fc", "dr_kwh"), 0.0)
        for _ in range(144):
            if model is None:
                dec = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=dec: d
                a = np.zeros(env.action_space.shape, np.float32)
            else:
                a = model.predict(obs, deterministic=True)[0]
            obs, _, _, _, info = env.step(a); env._decode = decode
            ns = prev = info["network_state"]; shed = env._dr_shed_kw() / 6
            k["grid"] += ns.total_cost_eur_step; k["dr"] += shed * 0.20; k["dr_kwh"] += shed
            k["co2"] += ns.total_co2_kg_step; k["unmet"] += ns.unmet_demand_kw / 6; k["curt"] += ns.total_curtailed_kw / 6
            k["el"] += sum(n.electrolyzer_kw for n in ns.nodes.values()) / 6; k["fc"] += sum(n.fuel_cell_kw for n in ns.nodes.values()) / 6
        k["dh2"] = env._total_h2() - h0
        k["corr15"] = k["grid"] + k["dr"] - 1.5 * k["dh2"]; k["corr4"] = k["grid"] + k["dr"] - 4.0 * k["dh2"]
        rows.append(k)
    return pol, rows

if __name__ == "__main__":
    with Pool(min(6, len(POL))) as p:
        res = dict(p.map(run, POL))
    json.dump(res, open(f"{OUT}/eval_{'_'.join(NAMES)}.json", "w"))
    K = ("grid", "dr", "dh2", "corr15", "corr4", "co2", "unmet", "curt", "el", "fc", "dr_kwh")
    print(f"{'politica':12s}" + "".join(f"{k:>9s}" for k in K))
    for pol in POL:
        print(f"{pol:12s}" + "".join(f"{np.mean([r[k] for r in res[pol]]):9.0f}" for k in K))
    avg = lambda n, k: np.mean([[r[k] for r in res[f"{n}_s{s}"]] for s in (0, 1)], axis=0)
    cl = lambda k: np.array([r[k] for r in res["classico"]])
    print("\nconfronti appaiati (media 2 seed, ± err. std, 30 giornate):")
    for n in NAMES:
        line = f"  {n:10s} vs classico: corr15 {np.mean(avg(n,'corr15')-cl('corr15')):7.0f} ± {np.std(avg(n,'corr15')-cl('corr15'))/np.sqrt(30):4.0f}"
        if n != NAMES[0]:
            b = NAMES[0]
            for k in ("corr15", "corr4", "co2", "unmet"):
                d = avg(n, k) - avg(b, k)
                line += f" | vs {b} {k} {d.mean():7.0f} ± {d.std()/np.sqrt(30):4.0f}"
        print(line)
    print("seed singoli corr15:", {pol: round(float(np.mean([r['corr15'] for r in res[pol]]))) for pol in POL})
