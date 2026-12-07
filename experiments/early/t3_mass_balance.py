import numpy as np
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.models.h2_pipeline import H2PipelineModel
lost = {}
orig = H2PipelineModel.step
def step(self, dt, ctx):
    st = orig(self, dt, ctx)
    lost[self.component_id] = lost.get(self.component_id, 0) + (ctx.get("flow_request_kg_h", 0) - st["flow_kg_h"]) * dt / 3600
    return st
H2PipelineModel.step = step
topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
for name, setup in [("EL Foggia=1", {"foggia": 1.0}), ("EL tutti=1", {"foggia": 1, "napoli": 1, "milano": 1})]:
    lost.clear()
    env = NetworkH2GridEnv(topo); env.reset(seed=109); tw = env._twin
    ids = env._site_ids; a = np.zeros(3*len(ids), dtype=np.float32)
    for s, v in setup.items(): a[3*ids.index(s)] = v
    socmax = {s: 0 for s in ids}
    for k in range(144):
        env.step(a)
        for sid, n in tw.network_state.nodes.items(): socmax[sid] = max(socmax[sid], n.h2_soc)
    print(name, "| lost kg", {k: round(v, 1) for k, v in lost.items()}, "| socmax", {k: round(v, 3) for k, v in socmax.items()},
          "| linepack", {k: round(p.linepack_kg, 1) for k, p in tw._pipe_models.items()})
