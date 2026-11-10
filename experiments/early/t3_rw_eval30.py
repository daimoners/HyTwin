"""Rete grande, 5 simulazioni da 30 giorni di fila (seed 4000-4004): costo (rete + DR), CO2, unmet, H2 stoccato. Uso: python t3_rw_eval30.py BASE VARIANTE"""
import sys, numpy as np
from multiprocessing import Pool
OUT = "output/t3_reward"; B, V = sys.argv[1], sys.argv[2]; DAYS = 30; SEEDS = range(4000, 4005)
POL = ["classico"] + [f"{n}_s{s}" for n in (B, V) for s in (0, 1)]

def run(pol):
    from stable_baselines3 import PPO
    from hytwin.simulation.scenario import Scenario
    from hytwin.rl.network_environment import NetworkH2GridEnv
    from hytwin.control.network_controller import NetworkClassicalController
    env = NetworkH2GridEnv(Scenario.from_yaml("config/italy_network_large.yaml").topology(), episode_steps=DAYS * 144); decode = env._decode
    model = PPO.load(f"{OUT}/{pol}/model.zip", device="cpu") if pol != "classico" else None
    n = len(SEEDS); cost = np.zeros((n, DAYS)); co2 = np.zeros((n, DAYS)); unmet = np.zeros((n, DAYS)); h2 = np.zeros((n, DAYS + 1))
    for i, seed in enumerate(SEEDS):
        obs, _ = env.reset(seed=seed); h2[i, 0] = env._total_h2()
        ctrl = NetworkClassicalController.from_network(env._twin, soc_target=0.5); prev = None
        for k in range(DAYS * 144):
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
    return pol, (cost, co2, unmet, h2)

if __name__ == "__main__":
    with Pool(len(POL)) as p:
        res = dict(p.map(run, POL))
    print(f"H2 iniziale {res['classico'][3][:, 0].mean():.0f} kg")
    for pol in POL:
        cost, co2, unmet, h2 = res[pol]
        print(f"{pol:11s} costo {cost.sum(1).mean():7.0f} €  CO2 {co2.sum(1).mean():7.0f} kg  unmet {unmet.sum(1).mean():6.0f} kWh  "
              f"H2 a fine giorno 1/10/20/30: {h2[:, 1].mean():.0f}/{h2[:, 10].mean():.0f}/{h2[:, 20].mean():.0f}/{h2[:, 30].mean():.0f} kg  "
              f"costo giorni 21-30 {cost[:, 20:].sum(1).mean():6.0f} €")
    avg = lambda n, j: np.mean([res[f"{n}_s{s}"][j] for s in (0, 1)], axis=0)
    dc = avg(V, 0).sum(1) - avg(B, 0).sum(1); dco2 = avg(V, 1).sum(1) - avg(B, 1).sum(1)
    dh = (avg(V, 3)[:, -1] - avg(V, 3)[:, 0]) - (avg(B, 3)[:, -1] - avg(B, 3)[:, 0])
    se = lambda x: x.std() / np.sqrt(len(x))
    print(f"\n{V} - {B} su 30 giorni (media 2 seed, ± err. std su {len(SEEDS)} simulazioni):")
    print(f"  costo {dc.mean():.0f} ± {se(dc):.0f} € ({100 * dc.mean() / avg(B, 0).sum(1).mean():.1f}%), CO2 {dco2.mean():.0f} ± {se(dco2):.0f} kg ({100 * dco2.mean() / avg(B, 1).sum(1).mean():.1f}%), ΔH2 a fine periodo {dh.mean():.0f} kg")
    print(f"  valore dell'H2 di pareggio: {-dc.mean() / -dh.mean():.2f} €/kg" if dh.mean() < 0 else "  la variante non ha meno H2 a fine periodo")
    d10 = avg(V, 0)[:, 20:].sum(1) - avg(B, 0)[:, 20:].sum(1)
    print(f"  solo giorni 21-30: costo {d10.mean():.0f} ± {se(d10):.0f} €")
    for n in (B, V):
        d = avg(n, 0).sum(1) - res["classico"][0].sum(1); dd = avg(n, 1).sum(1) - res["classico"][1].sum(1)
        print(f"  {n} - classico: costo {d.mean():.0f} ± {se(d):.0f} €, CO2 {dd.mean():.0f} ± {se(dd):.0f} kg")
