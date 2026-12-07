"""LP passo 2: 1 giorno, stessi giorni della valutazione (seed 2000-2004): ottimo ideale e ottimo rigiocato nel simulatore."""
import sys, time, functools, numpy as np
import hytwin.rl.network_environment as ne
from hytwin.simulation.scenario import Scenario
from hytwin.network.lp_benchmark import solve_episode, replay
net = sys.argv[1]; days = int(sys.argv[2]) if len(sys.argv) > 2 else 1
if "nosens" in sys.argv: ne.NetworkTwin = functools.partial(ne.NetworkTwin, enable_sensors=False)
topo = Scenario.from_yaml(f"config/italy_network_{net}.yaml").topology()
f = lambda r: f"costo {r['cost']:7.0f} | +H2 {r['cost'] - 1.5 * r['dh2']:7.0f} | CO2 {r['co2']:6.0f} | unmet {r['unmet']:5.0f} | curt {r['curt']:6.0f} | dH2 {r['dh2']:5.0f}"
for seed in range(2000, 2005):
    env = ne.NetworkH2GridEnv(topo, episode_steps=144 * days); env.reset(seed=seed)
    t0 = time.time(); r = solve_episode(env, 144 * days); ts = time.time() - t0
    rp = replay(env, seed, r["actions"])
    print(f"{seed} LP   {f(r)} | {ts:.1f} s, {r['n_vars']} variabili, EL {r['el_kwh']:.0f} FC {r['fc_kwh']:.0f} DR {r['dr_kwh']:.0f} kWh")
    print(f"{seed} sim  {f(rp)}")
