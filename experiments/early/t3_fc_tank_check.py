import numpy as np
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
env = NetworkH2GridEnv(topo); env.reset(seed=0)
ids = env._site_ids; m = ids.index("milano")
a = np.zeros(3*len(ids), dtype=np.float32); a[3*m+1] = 1.0

for k in range(144):
    env.step(a); net = env._twin
    tw = net.site("milano")
    soc = sum(t.soc for t in net._tanks_by_site["milano"]) / len(net._tanks_by_site["milano"])
    fc = round(net.network_state.nodes["milano"].fuel_cell_kw, 1)
    if k % 12 == 0 or soc < 0.01: print(k, round(soc, 3), fc)
    if soc < 0.001 and k > 80: break
