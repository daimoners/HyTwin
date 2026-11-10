import numpy as np
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
env = NetworkH2GridEnv(topo); env.reset(seed=0)
a = np.zeros(env.action_space.shape, dtype=np.float32); rows = []
for ep in range(40):
    env.reset(); d = env._ts; T = {}; pmax = 0; unmet = 0; load = 0; imp_cost = 0
    done = False
    while not done:
        _, r, _, done, info = env.step(a); ns = info["network_state"]
        for k, v in info["reward_terms"].items(): T[k] = T.get(k, 0) + v
        pmax = max(pmax, max(n.price_eur_kwh for n in ns.nodes.values())); unmet += ns.unmet_demand_kw/6; load += ns.total_load_kw/6
        imp_cost += ns.total_cost_eur_step
    rows.append((sum(T.values()), d, pmax, unmet, load, imp_cost, T))
rows.sort(key=lambda x: x[0])
for tot, d, pmax, unmet, load, cost, T in rows[:4] + rows[-3:]:
    print(f"{tot:8.1f} {d:%Y-%m-%d %a} pmax {pmax:.2f} unmet {unmet:6.0f} kWh/{load:6.0f} cost {cost:6.0f}€ |", " ".join(f"{k[:5]} {v:.0f}" for k, v in T.items()))
