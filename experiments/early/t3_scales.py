"""Scale reali dei termini con date casuali: spento e classico, 40 giornate (seed 1000-1039)."""
import sys
import numpy as np
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.control.network_controller import NetworkClassicalController
topo = Scenario.from_yaml(sys.argv[1] if len(sys.argv) > 1 else "config/italy_network_pilot.yaml").topology()
env = NetworkH2GridEnv(topo); decode = env._decode
for name in ("spento", "classico"):
    cost, co2, curt, R = [], [], [], []
    for seed in range(1000, 1040):
        obs, _ = env.reset(seed=seed); ctrl = NetworkClassicalController.from_network(env._twin, soc_target=0.5); prev = None; r = 0
        for _ in range(144):
            if name == "classico":
                dec = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=dec: d
            obs, rew, *_, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32)); env._decode = decode
            prev = info["network_state"]; r += rew
            cost.append(prev.total_cost_eur_step); co2.append(prev.total_co2_kg_step); curt.append(prev.total_curtailed_kw)
        R.append(r)
    c = np.array(cost)
    print(f"{len(topo.site_ids)} siti, {name}: cost/step mean {c.mean():.1f} |mean| {np.abs(c).mean():.1f} median {np.median(c):.1f} p90 {np.percentile(c,90):.1f} max {c.max():.0f} | co2 mean {np.mean(co2):.1f} | curt mean {np.mean(curt):.0f} | R mean {np.mean(R):.0f} std {np.std(R):.0f}")
