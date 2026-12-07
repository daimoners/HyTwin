"""Registra una giornata (o più) RL e classico sulla rete grande, per il video del ragionamento dell'agente.

Uso (dalla cartella HyTwin, con la sua .venv):
    .venv/Scripts/python ../Documents/HyTwin_report_CNR/video/log_episodio.py --seeds 2000-2029

Per ogni seed scrive out/seed<N>.json con, per ogni step da 10 min:
  stato per sito (soc, carico, rinnovabili, prezzo, EL, FC, rete, curtailment, unmet), flussi sulle linee,
  azioni, V(s) del critic (solo RL), azione controfattuale senza previsione di rinnovabili (solo RL),
  costo/CO2 dello step. RL e classico usano lo stesso seed: stesso giorno, meteo e previsioni.
"""
import argparse, json, os
import numpy as np
import torch
from stable_baselines3 import PPO
from hytwin.simulation.scenario import Scenario
from hytwin.rl import network_environment as ne
from hytwin.control.network_controller import NetworkClassicalController

QUI = os.path.dirname(os.path.abspath(__file__))
H2_EUR_KG = 1.5        # come nelle valutazioni del Task 3


def ren_forecast_idx(env):
    """Indici delle feature 'rinnovabili previste' (per sito × finestra) nell'osservazione."""
    base = ne.N_SITE_OBS * env._n + ne.N_GLOBAL_OBS + ne.N_FORECAST
    nw = len(ne.FORECAST_WINDOWS_H)
    return [base + (s * nw + w) * 3 for s in range(env._n) for w in range(nw)]


def nodes(ns, env):
    return {sid: {k: round(float(getattr(ns.nodes[sid], k)), 3) for k in (
        "h2_soc", "load_kw", "renewable_kw", "price_eur_kwh", "electrolyzer_kw", "fuel_cell_kw",
        "grid_import_kw", "grid_export_kw", "curtailed_kw", "unmet_kw", "link_import_kw", "link_export_kw")}
        for sid in env.site_ids}


def run(env, model, seed, steps):
    obs, _ = env.reset(seed=seed)
    h0, ctrl, prev, decode = env._total_h2(), NetworkClassicalController.from_network(env._twin, soc_target=0.5), None, env._decode
    ren_idx = ren_forecast_idx(env)
    out = {"start": env._ts.isoformat(), "steps": []}
    for _ in range(steps):
        row = {"ts": env._ts.isoformat()}
        if model is None:
            dec = ctrl.compute_actions(prev, env._ts)
            env._decode = lambda _x, d=dec: d
            a = np.zeros(env.action_space.shape, np.float32)
            row["setpoint"] = {sid: {cid: v for cid, v in comp.items()} for sid, comp in dec.items()}
        else:
            a = model.predict(obs, deterministic=True)[0]
            with torch.no_grad():
                row["value"] = float(model.policy.predict_values(model.policy.obs_to_tensor(obs)[0])[0, 0])
            cf = obs.copy(); cf[ren_idx] = 0.0          # "cosa farebbe senza previsione di sole/vento"
            row["action"] = np.round(a, 3).tolist()
            row["action_no_ren_fc"] = np.round(model.predict(cf, deterministic=True)[0], 3).tolist()
            row["obs"] = np.round(obs, 3).tolist()
        obs, r, _, _, info = env.step(a)
        env._decode = decode
        ns = prev = info["network_state"]
        row.update(reward=round(r, 4), cost_eur=round(ns.total_cost_eur_step + env._dr_shed_kw() / 6 * 0.2, 3),
                   co2_kg=round(ns.total_co2_kg_step, 3), h2_kg=round(env._total_h2(), 3),
                   nodes=nodes(ns, env),
                   links={lid: {"flow": round(l.flow, 2), "util": round(l.utilization, 3)} for lid, l in ns.links.items()})
        out["steps"].append(row)
    h1 = out["steps"][-1]["h2_kg"]
    out["cost_eur_h2adj"] = round(sum(s["cost_eur"] for s in out["steps"]) - (h1 - h0) * H2_EUR_KG, 1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join(QUI, "modelli", "migliore_seed1.zip"))
    p.add_argument("--config", default="config/italy_network_large.yaml")
    p.add_argument("--seeds", default="2000-2029")
    p.add_argument("--days", type=int, default=1)
    a = p.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    topo = Scenario.from_yaml(a.config).topology()
    model = PPO.load(a.model, device="cpu")
    steps = 144 * a.days
    mk = lambda: ne.NetworkH2GridEnv(topo, episode_steps=steps, forecast="noisy")
    assert model.observation_space.shape == mk().observation_space.shape, "modello e ambiente non compatibili"
    env = mk()
    meta = {
        "sites": {sid: {"lat": topo.sites[sid].location.lat, "lon": topo.sites[sid].location.lon,
                        "el_kw": env._el_cap[sid], "fc_kw": env._fc_cap[sid]} for sid in env.site_ids},
        "links": {lid: {"from": l.from_site, "to": l.to_site, "type": l.link_type.value} for lid, l in topo.links.items()},
        "act_slots": env._act_slots,
    }
    os.makedirs(os.path.join(QUI, "out"), exist_ok=True)
    for seed in seeds:
        res = {"seed": seed, "meta": meta, "rl": run(mk(), model, seed, steps), "classico": run(mk(), None, seed, steps)}
        assert res["rl"]["start"] == res["classico"]["start"]
        with open(os.path.join(QUI, "out", f"seed{seed}.json"), "w") as f:
            json.dump(res, f)
        print(seed, res["rl"]["start"][:10], "RL", res["rl"]["cost_eur_h2adj"], "classico", res["classico"]["cost_eur_h2adj"])


if __name__ == "__main__":
    main()
