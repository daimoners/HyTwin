"""Rete grande, 10 simulazioni da 7 giorni (seed 3000-3009): costo, CO2, H2 stoccato giorno per giorno. Uso: python t3_rw_eval7.py NOME ..."""
import sys, numpy as np
from multiprocessing import Pool
OUT = "output/t3_reward"
POL = ["classico"] + [f"{n}_s{s}" for n in sys.argv[1:] for s in (0, 1)]

def run(pol):
    from stable_baselines3 import PPO
    from hytwin.simulation.scenario import Scenario
    from hytwin.rl.network_environment import NetworkH2GridEnv
    from hytwin.control.network_controller import NetworkClassicalController
    env = NetworkH2GridEnv(Scenario.from_yaml("config/italy_network_large.yaml").topology(), episode_steps=1008); decode = env._decode
    model = PPO.load(f"{OUT}/{pol}/model.zip", device="cpu") if pol != "classico" else None
    cost = np.zeros((10, 7)); co2 = np.zeros((10, 7)); h2 = np.zeros((10, 8)); unmet = np.zeros((10, 7))
    for i, seed in enumerate(range(3000, 3010)):
        obs, _ = env.reset(seed=seed); h2[i, 0] = env._total_h2()
        ctrl = NetworkClassicalController.from_network(env._twin, soc_target=0.5); prev = None
        for k in range(1008):
            if model is None:
                dec = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=dec: d
                a = np.zeros(env.action_space.shape, np.float32)
            else:
                a = model.predict(obs, deterministic=True)[0]
            obs, _, _, _, info = env.step(a); env._decode = decode
            ns = prev = info["network_state"]; d = k // 144
            cost[i, d] += ns.total_cost_eur_step + env._dr_shed_kw() / 6 * 0.20
            co2[i, d] += ns.total_co2_kg_step; unmet[i, d] += ns.unmet_demand_kw / 6
            if k % 144 == 143: h2[i, d + 1] = env._total_h2()
    return pol, cost, co2, h2, unmet

if __name__ == "__main__":
    with Pool(len(POL)) as p:
        res = {r[0]: r[1:] for r in p.map(run, POL)}
    print("capacità/contenuto iniziale H2 totale (kg):", round(res["classico"][2][:, 0].mean()))
    for pol in POL:
        cost, co2, h2, unmet = res[pol]
        print(f"\n{pol}: totale 7 giorni costo {cost.sum(1).mean():.0f} €, CO2 {co2.sum(1).mean():.0f} kg, unmet {unmet.sum(1).mean():.0f} kWh, ΔH2 {(h2[:, 7] - h2[:, 0]).mean():.0f} kg")
        print("  costo per giorno:", np.round(cost.mean(0)).astype(int).tolist())
        print("  CO2 per giorno:  ", np.round(co2.mean(0)).astype(int).tolist())
        print("  H2 a fine giorno:", np.round(h2.mean(0)).astype(int).tolist())
    avg = lambda n, j: np.mean([res[f"{n}_s{s}"][j].sum(1) for s in (0, 1)], axis=0)
    for n in sys.argv[2:]:
        b = sys.argv[1]
        dc = avg(n, 0) - avg(b, 0); dco2 = avg(n, 1) - avg(b, 1)
        dh = np.mean([res[f"{n}_s{s}"][2][:, 7] - res[f"{n}_s{s}"][2][:, 0] for s in (0, 1)], axis=0) - np.mean([res[f"{b}_s{s}"][2][:, 7] - res[f"{b}_s{s}"][2][:, 0] for s in (0, 1)], axis=0)
        print(f"\n{n} - {b} su 7 giorni: costo {dc.mean():.0f} ± {dc.std()/np.sqrt(10):.0f} €, CO2 {dco2.mean():.0f} ± {dco2.std()/np.sqrt(10):.0f} kg, ΔH2 {dh.mean():.0f} kg")
        print(f"  costo corretto (ΔH2 a 1,5 €/kg): {(dc - 1.5 * dh).mean():.0f} ± {(dc - 1.5 * dh).std()/np.sqrt(10):.0f} €;  a 4 €/kg: {(dc - 4 * dh).mean():.0f} €")
