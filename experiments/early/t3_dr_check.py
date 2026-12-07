import numpy as np
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
for dr in (0.0, 1.0):
    tot = {}
    for seed in (101, 102, 103):
        env = NetworkH2GridEnv(topo); env.reset(seed=seed)
        a = np.zeros(3*len(env._site_ids), dtype=np.float32); a[2::3] = dr
        done = False
        while not done:
            _, r, _, done, info = env.step(a)
            for k, v in info["reward_terms"].items(): tot[k] = tot.get(k, 0) + v/3
    print(f"DR={dr}: total {sum(tot.values()):.1f} | " + ", ".join(f"{k} {v:.1f}" for k, v in tot.items()))
