"""Quanto vale un dispatch elettrico ottimo a ogni step (senza previsioni)?
Sostituisce, solo qui, dispatch_electric_lines del simulatore con un LP per step: flussi sulle linee, acquisto, vendita,
taglio e domanda non servita per sito, al costo minimo di quello step. Stesse decisioni di EL/FC/DR del controllore.
Valuta classico e RL migliore (previsioni, gamma 0,99, 8M step, seed 0-3) con dispatch originale e ottimo."""
import os, sys, json, glob, numpy as np
from multiprocessing import Pool
import hytwin.network.network_twin as nt
from hytwin.network.network_state import LinkFlow
from hytwin.network.topology import LinkType
from scipy.optimize import linprog
CUR = {}
VOLL = 10.0

def lp_lines(topology, line_models, net_by_site, dt, ts):
    tw = CUR["twin"]; sites = list(topology.site_ids); S = len(sites); ix = {s: i for i, s in enumerate(sites)}
    lines = topology.links_by_type(LinkType.ELECTRIC_LINE); L = len(lines)
    # variabili: fa[L], fb[L], imp[S], exp[S], curt[S], unmet[S]
    n = 2 * L + 4 * S; c = np.zeros(n); ub = np.zeros(n); A = np.zeros((S, n)); b = np.zeros(S)
    for k, l in enumerate(lines):
        m = line_models[l.id]; loss = m._loss_fraction; a, bb = ix[l.from_site], ix[l.to_site]
        ub[k] = m._max_kw; ub[L + k] = m._max_kw if m._bidirectional else 0.0
        A[a, k] -= 1; A[bb, k] += 1 - loss; A[bb, L + k] -= 1; A[a, L + k] += 1 - loss
    for i, s in enumerate(sites):
        gi = tw._grid_info[s]; cm = tw._sites[s].cost_model
        buy = cm.get_buy_price(ts) if cm is not None else 0.15
        sell = cm.get_sell_price(ts) if cm is not None else buy * 0.28
        avail = any(g.available for g in tw._grid_conn_by_site[s]) if tw._grid_conn_by_site[s] else False
        o = 2 * L + 4 * i
        c[o:o + 4] = (buy, -sell, 0.0, VOLL)
        ub[o:o + 4] = (gi["max_import_kw"] if avail else 0.0, gi["max_export_kw"], np.inf, np.inf)
        A[i, o:o + 4] = (1, -1, -1, 1)
        b[i] = -net_by_site[s]          # net + flows + imp - exp - curt + unmet = 0
    r = linprog(c, A_eq=A, b_eq=b, bounds=list(zip(np.zeros(n), ub)), method="highs")
    f = r.x if r.status == 0 else np.zeros(n)
    link_flows, link_in, link_out = {}, {s: 0.0 for s in sites}, {s: 0.0 for s in sites}
    for k, l in enumerate(lines):
        m = line_models[l.id]; a, bb = l.from_site, l.to_site
        req = f[k] - f[L + k]
        st = m.step(dt, {"power_request_kw": req, "timestamp": ts})
        inj, dlv = abs(st["flow_kw"]), abs(st["delivered_kw"])
        snd, rcv = (a, bb) if st["flow_kw"] >= 0 else (bb, a)
        if inj > 1e-9:
            net_by_site[snd] -= inj; net_by_site[rcv] += dlv; link_out[snd] += inj; link_in[rcv] += dlv
        link_flows[l.id] = LinkFlow(link_id=l.id, link_type=l.link_type.value, from_site=a, to_site=bb, flow=st["flow_kw"],
                                    delivered=st["delivered_kw"], loss=st["loss_kw"], utilization=st["utilization"],
                                    available=bool(st["available"] > 0.5))
    return link_flows, link_in, link_out

def episodes(env, model, seeds, steps):
    from hytwin.control.network_controller import NetworkClassicalController as C
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed); CUR["twin"] = env._twin; h0 = env._total_h2(); ctrl = C.from_network(env._twin, soc_target=0.5); prev = None; decode = env._decode
        tot = np.zeros(4)
        for _ in range(steps):
            if model is None:
                dec = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=dec: d; a = np.zeros(env.action_space.shape, np.float32)
            else:
                a = model.predict(obs, deterministic=True)[0]
            obs, _, _, _, info = env.step(a); env._decode = decode
            ns = prev = info["network_state"]
            tot += (ns.total_cost_eur_step + env._dr_shed_kw() / 6 * 0.2, ns.total_co2_kg_step, ns.unmet_demand_kw / 6, ns.total_curtailed_kw / 6)
        rows.append(list(tot) + [env._total_h2() - h0])
    return rows

def run(job):
    pol, path, disp = job
    if disp == "lp":
        nt.dispatch_electric_lines = lp_lines
    from stable_baselines3 import PPO
    from hytwin.simulation.scenario import Scenario
    from hytwin.rl.network_environment import NetworkH2GridEnv
    topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
    fc = "none" if path is None else "noisy"
    model = PPO.load(path, device="cpu") if path else None
    return (pol, disp), {"30g": episodes(NetworkH2GridEnv(topo, episode_steps=30 * 144, forecast=fc), model, range(4000, 4005), 30 * 144),
                         "1g": episodes(NetworkH2GridEnv(topo, forecast=fc), model, range(2000, 2030), 144)}

if __name__ == "__main__":
    rl = sorted(glob.glob(os.path.expanduser("~/t3_night/results/*A1_fc_g099_1g_s[0-3]/ckpt_8000000.zip")))
    jobs = [(p, m, d) for d in ("greedy", "lp") for p, m in [("classico", None)] + [(f"rl_s{i}", x) for i, x in enumerate(rl)]]
    with Pool(len(jobs)) as pool:
        res = dict(pool.map(run, jobs))
    json.dump({f"{k[0]}|{k[1]}": v for k, v in res.items()}, open(os.path.expanduser("~/t3_script/dispatch_eval.json"), "w"))
    for t in ("30g", "1g"):
        print(f"\n== {t}: costo € | costo+H2 € | CO2 kg | unmet kWh | curt kWh | dH2")
        for pol in ["classico"] + [f"rl_s{i}" for i in range(len(rl))]:
            for d in ("greedy", "lp"):
                a = np.array(res[(pol, d)][t]).mean(0)
                print(f"{pol:9s} {d:6s} {a[0]:9.0f} {a[0] - 1.5 * a[4]:9.0f} {a[1]:9.0f} {a[2]:7.0f} {a[3]:9.0f} {a[4]:6.0f}")
