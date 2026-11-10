"""Task 4 punto 2: confronto per aspetti (energia, rete, idrogeno, costi) tra none, classico e RL migliore.

Stesse condizioni della notte 3: 30 giorni seed 4000-4014, giornata singola seed 2000-2029.
Uso (in ~/HyTwin, venv attivo):  python experiments/eval/t4_aspetti.py OUT.json [pool]
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np

CFG = "config/italy_network_large.yaml"
RES = __import__("os").path.expanduser("~/t3_night/results")
RL = [f"{RES}/{j}/ckpt_8000000.zip" for j in
      ("301__P1_fc_8M_s0", "305__P1_fc_8M_s1", "309__P1_fc_8M_s2", "313__P1_fc_8M_s3", "321__P1_fc_8M_s4", "324__P1_fc_8M_s5")]
KEYS = ["ren", "curt", "load", "dr", "unmet", "el", "fc", "imp", "exp", "imp_eur", "net_eur", "line",
        "h2_prod", "h2_cons", "h2_pipe", "co2", "fc_starts"]


def episode(ctrl_name, model_path, seed, days):
    from hytwin.rl.network_environment import NetworkH2GridEnv
    from hytwin.simulation.scenario import Scenario
    from hytwin.control.network_controller import NetworkClassicalController
    topo = Scenario.from_yaml(CFG).topology()
    steps = days * 144
    env = NetworkH2GridEnv(topo, forecast="noisy", **({"episode_steps": steps} if days > 1 else {}))
    model = None
    if model_path:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
    obs, _ = env.reset(seed=seed)
    h0 = env._total_h2()
    sites = list(env._site_ids)
    clas = NetworkClassicalController.from_network(env._twin, soc_target=0.5) if ctrl_name == "classico" else None
    decode, prev = env._decode, None
    t = dict.fromkeys(KEYS, 0.0)
    fc_on = dict.fromkeys(sites, False)
    low = dict.fromkeys(sites, 0)          # passi con SOC sotto il 5%
    soc_sum = dict.fromkeys(sites, 0.0)
    for _ in range(steps):
        if model is not None:
            a = model.predict(obs, deterministic=True)[0]
        else:
            if clas is not None:
                dec = clas.compute_actions(prev, env._ts)
            else:
                dec = {s: env._twin._naive_site_actions(s) for s in sites}
            env._decode = lambda _x, d=dec: d
            a = np.zeros(env.action_space.shape, np.float32)
        obs, _, _, _, info = env.step(a)
        env._decode = decode
        ns = prev = info["network_state"]
        t["dr"] += env._dr_shed_kw() / 6
        t["co2"] += ns.total_co2_kg_step
        t["net_eur"] += ns.total_cost_eur_step
        for s in sites:
            n = ns.nodes[s]; ph = n.physical; gp = n.grid_state.physical
            t["ren"] += ph["renewable_kw"] / 6; t["curt"] += n.curtailed_kw / 6
            t["load"] += ph["load_kw"] / 6; t["unmet"] += n.unmet_kw / 6
            t["el"] += ph["electrolyzer_kw"] / 6; t["fc"] += ph["fuel_cell_kw"] / 6
            t["imp"] += n.grid_import_kw / 6; t["exp"] += n.grid_export_kw / 6
            t["imp_eur"] += n.grid_import_kw / 6 * n.price_eur_kwh
            t["line"] += n.link_import_kw / 6
            t["h2_prod"] += gp["h2_production_kg_h"] / 6; t["h2_cons"] += gp["h2_consumption_kg_h"] / 6
            t["h2_pipe"] += n.h2_pipeline_in_kg_h / 6
            on = ph["fuel_cell_kw"] > 1.0
            t["fc_starts"] += on and not fc_on[s]; fc_on[s] = on
            soc_sum[s] += n.h2_soc; low[s] += n.h2_soc < 0.05
    t["dh2"] = env._total_h2() - h0
    t["soc_mean"] = {s: soc_sum[s] / steps for s in sites}
    t["soc_low_frac"] = {s: low[s] / steps for s in sites}
    t["soc_end"] = {s: float(ns.nodes[s].h2_soc) for s in sites}
    t["cost_corr"] = t["net_eur"] + t["dr"] * 0.2 - 1.5 * t["dh2"]
    return t


def job(j):
    name, path, seed, days = j
    return name, days, seed, episode(name.split("_")[0], path, seed, days)


if __name__ == "__main__":
    out, pool = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6
    ctrls = [("none", None), ("classico", None)] + [(f"rl_s{i}", p) for i, p in enumerate(RL)]
    jobs = [(n, p, s, 30) for n, p in ctrls for s in range(4000, 4015)] + \
           [(n, p, s, 1) for n, p in ctrls for s in range(2000, 2030)]
    jobs.sort(key=lambda j: -j[3])           # prima i lunghi
    t0 = time.time(); res = {}
    with Pool(pool) as pl:
        for i, (name, days, seed, t) in enumerate(pl.imap_unordered(job, jobs)):
            res.setdefault(name, {}).setdefault(f"{days}g", {})[seed] = t
            if i % 20 == 0:
                print(i, len(jobs), round(time.time() - t0), flush=True)
                json.dump(res, open(out, "w"))
    json.dump(res, open(out, "w"))
    print("fatto", round(time.time() - t0))
