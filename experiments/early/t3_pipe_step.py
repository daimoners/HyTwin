import numpy as np
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
env = NetworkH2GridEnv(topo); env.reset(seed=109)
ids = env._site_ids; a = np.zeros(3*len(ids), dtype=np.float32); a[3*ids.index("foggia")] = 1.0
tank = lambda: sum(t.mass_kg for ts in env._twin._tanks_by_site.values() for t in ts)
prev = tank(); new, old = [], []
for k in range(144):
    if k == 36: a[:] = 0
    _, _, _, _, info = env.step(a)
    new.append(info["reward_terms"]["storage"]); now = tank(); old.append((now-prev)*4/5); prev = now
new, old = np.array(new), np.array(old)
g = 0.99 ** np.arange(144)
lp = sum(p.linepack_kg for p in env._twin._pipe_models.values())
print(f"linepack end {lp:.1f} kg | disc new {(g*new).sum():.2f} old {(g*old).sum():.2f} | max |diff| {np.abs(new-old).max():.2f}")
print(f"sum new {new.sum():.2f} old {old.sum():.2f} | min/step new {new.min():.2f} old {old.min():.2f} | steps <0: new {(new<-1e-9).sum()} old {(old<-1e-9).sum()}")
