import numpy as np, collections
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
env = NetworkH2GridEnv(topo)
env.reset(seed=5); d1 = env._ts; env.reset(seed=5); d2 = env._ts
print("same seed -> same date:", d1 == d2, d1.date())
env.reset(seed=0); months = collections.Counter(); wd = collections.Counter(); prices = []; tot = []
a = np.zeros(env.action_space.shape, dtype=np.float32)
for ep in range(40):
    env.reset(); months[env._ts.month] += 1; wd[env._ts.weekday()] += 1; r = 0
    done = False
    while not done:
        _, rew, _, done, info = env.step(a); r += rew
        prices.append(max(n.price_eur_kwh for n in info["network_state"].nodes.values()) if hasattr(next(iter(info["network_state"].nodes.values())), "price_eur_kwh") else np.nan)
    tot.append(r)
print("months", dict(sorted(months.items())), "| weekdays", dict(sorted(wd.items())))
print("reward spento: mean %.1f std %.1f min %.1f max %.1f" % (np.mean(tot), np.std(tot), min(tot), max(tot)))
print("max price", np.nanmax(prices))
