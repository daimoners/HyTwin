"""Bilancio con valori dei sensori (come oggi) e con valori fisici nella STESSA simulazione (rete grande).
Le decisioni e la simulazione restano quelle attuali; il bilancio fisico è calcolato a parte, su copie delle linee,
con lo stesso dispatch greedy e le stesse regole di acquisto/vendita/taglio."""
import sys, copy, numpy as np
import hytwin.network.network_twin as nt
from hytwin.models import WindTurbineModel, PhotovoltaicModel, ElectrolyzerModel, FuelCellModel, EnergyLoadModel
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.control.network_controller import NetworkClassicalController as C
from hytwin.simulation.scenario import Scenario
KEY = {WindTurbineModel: ("power_kw", 1), PhotovoltaicModel: ("power_ac_kw", 1), FuelCellModel: ("power_kw", 1),
       ElectrolyzerModel: ("power_kw", -1), EnergyLoadModel: ("load_kw", -1)}
CUR = {}
orig = nt.dispatch_electric_lines

def raw(gt, fused):
    s = 0.0
    for nid, node in gt._nodes.items():
        k = KEY.get(type(node.model))
        if k:
            v = node.state.fused_values.get(k[0], 0.0) if fused else gt._sm.get(f"{nid}.{k[0]}", (None, 0.0))[1]
            s += k[1] * (v or 0.0)
    return s

def patched(topology, line_models, net, dt, ts):
    tw = CUR["twin"]
    phys = {s: net[s] + raw(tw._sites[s], False) - raw(tw._sites[s], True) for s in net}
    orig(topology, copy.deepcopy(line_models), phys, dt, ts)
    CUR["phys"] = phys
    return orig(topology, line_models, net, dt, ts)
nt.dispatch_electric_lines = patched

def econ(tw, nodes, net, ts, dt_h):
    cost = co2 = unmet = curt = 0.0
    for sid, n in nodes.items():
        info = tw._grid_info[sid]; x = net[sid]
        if x >= 0:
            e = min(x, info["max_export_kw"]); curt += x - e
            cm = tw._sites[sid].cost_model
            cost -= e * dt_h * (cm.get_sell_price(ts) if cm is not None else n.price_eur_kwh * 0.28)
        else:
            imp = min(-x, info["max_import_kw"]) if n.grid_available else 0.0
            unmet += -x - imp; cost += imp * dt_h * n.price_eur_kwh; co2 += imp * dt_h * info["carbon_factor"]
    return np.array([cost, co2, unmet * dt_h, curt * dt_h])

def run(env, model, seeds, steps):
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed); CUR["twin"] = env._twin; ctrl = C.from_network(env._twin, soc_target=0.5); prev = None; dec0 = env._decode
        fz, ph = np.zeros(4), np.zeros(4); dth = env._dt / 3600
        for _ in range(steps):
            if model is None:
                d = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=d: d; a = np.zeros(env.action_space.shape, np.float32)
            else:
                a = model.predict(obs, deterministic=True)[0]
            ts = env._ts
            obs, _, _, _, info = env.step(a); env._decode = dec0; ns = prev = info["network_state"]
            fz += (ns.total_cost_eur_step, ns.total_co2_kg_step, ns.unmet_demand_kw * dth, ns.total_curtailed_kw * dth)
            ph += econ(env._twin, ns.nodes, CUR["phys"], ns.timestamp, dth)
        rows.append((fz, ph))
    return rows

topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
model = None
if len(sys.argv) > 1:
    from stable_baselines3 import PPO
    model = PPO.load(sys.argv[1], device="cpu")
fc = "noisy" if model is not None else "none"
for lab, env, seeds, steps in (("1g", NetworkH2GridEnv(topo, forecast=fc), range(2000, 2030), 144),
                               ("30g", NetworkH2GridEnv(topo, forecast=fc, episode_steps=30 * 144), range(4000, 4002), 30 * 144)):
    r = run(env, model, seeds, steps)
    fz = np.array([x[0] for x in r]); ph = np.array([x[1] for x in r])
    for i, nm in enumerate(("costo rete €", "CO2 kg", "unmet kWh", "curt kWh")):
        d = ph[:, i] - fz[:, i]
        print(f"{lab} {nm:12s} sensori {fz[:, i].mean():9.0f} | fisico {ph[:, i].mean():9.0f} | diff {d.mean():+8.0f} ({100 * d.mean() / max(abs(fz[:, i].mean()), 1e-9):+5.1f}%) | |diff| per episodio media {np.abs(d).mean():7.0f}", flush=True)
