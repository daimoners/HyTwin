"""Perché l'RL taglia più rinnovabile del classico: 30 giorni (seed 4000), per sito."""
import sys, numpy as np
from collections import defaultdict
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.control.network_controller import NetworkClassicalController as C
from hytwin.simulation.scenario import Scenario
from hytwin.network.dispatch import site_soc
topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
model = None
if len(sys.argv) > 1:
    from stable_baselines3 import PPO
    model = PPO.load(sys.argv[1], device="cpu")
env = NetworkH2GridEnv(topo, forecast="noisy" if model else "none", episode_steps=30 * 144)
obs, _ = env.reset(seed=4000); ctrl = C.from_network(env._twin, soc_target=0.5); prev = None; dec0 = env._decode
A = defaultdict(lambda: defaultdict(float)); dth = env._dt / 3600; T = 30 * 144
el_cap = {s: env._el_cap[s] for s in env.site_ids}
for _ in range(T):
    if model is None:
        d = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=d: d; a = np.zeros(env.action_space.shape, np.float32)
    else:
        a = model.predict(obs, deterministic=True)[0]
    obs, _, _, _, info = env.step(a); env._decode = dec0; ns = prev = info["network_state"]
    for s, n in ns.nodes.items():
        x = A[s]; p = n.physical; tanks = env._twin._tanks_by_site[s]
        x["curt"] += n.curtailed_kw * dth; x["ren"] += p["renewable_kw"] * dth; x["el"] += p["electrolyzer_kw"] * dth
        x["exp"] += n.grid_export_kw * dth; x["lout"] += n.link_export_kw * dth
        if n.curtailed_kw > 1:
            x["curt_steps"] += 1
            x["curt_tankfull"] += site_soc(tanks) > 0.97 if tanks else 0
            x["curt_el_room"] += (el_cap[s] - p["electrolyzer_kw"]) * dth if el_cap[s] else 0
        x["soc"] += (site_soc(tanks) if tanks else 0) / T
        if el_cap[s]: x["el_hi"] += (p["electrolyzer_kw"] > 0.65 * el_cap[s]) / T
print("sito       taglio MWh  rinn MWh  EL MWh  vendita MWh  linee MWh | step con taglio: serbatoio pieno  EL libera (MWh) | SOC medio  EL>65%")
for s, x in A.items():
    cs = max(x["curt_steps"], 1)
    print(f"{s:10s} {x['curt']/1e3:9.0f} {x['ren']/1e3:9.0f} {x['el']/1e3:7.0f} {x['exp']/1e3:11.0f} {x['lout']/1e3:10.0f} | {x['curt_steps']:5.0f} {x['curt_tankfull']/cs:6.0%}  {x['curt_el_room']/1e3:10.0f} | {x['soc']:8.2f} {x['el_hi']:6.0%}")
print("totale taglio MWh", round(sum(x["curt"] for x in A.values()) / 1e3))
