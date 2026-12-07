"""Quanto spesso il taglio totale supera la soglia di saturazione del termine di ricompensa (500 kW): 30 giorni, seed 4000."""
import sys, numpy as np
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.control.network_controller import NetworkClassicalController as C
from hytwin.simulation.scenario import Scenario
topo = Scenario.from_yaml("config/italy_network_large.yaml").topology(); model = None
if len(sys.argv) > 1:
    from stable_baselines3 import PPO
    model = PPO.load(sys.argv[1], device="cpu")
env = NetworkH2GridEnv(topo, forecast="noisy" if model else "none", episode_steps=30 * 144)
obs, _ = env.reset(seed=4000); ctrl = C.from_network(env._twin, soc_target=0.5); prev = None; dec0 = env._decode; K = []
ref = env._rc.ref_curtail_kw
for _ in range(30 * 144):
    if model is None:
        d = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=d: d; a = np.zeros(env.action_space.shape, np.float32)
    else:
        a = model.predict(obs, deterministic=True)[0]
    obs, _, _, _, info = env.step(a); env._decode = dec0; prev = info["network_state"]; K.append(prev.total_curtailed_kw)
K = np.array(K); dth = env._dt / 3600; over = K > ref
print(f"step con taglio >0: {(K>1).mean():.0%} | soglia {ref:.0f} kW, sopra: {over.mean():.0%} | energia tagliata sopra soglia: {K[over].sum()/K.sum():.0%} | taglio medio sopra soglia: {K[over].mean():.0f} kW | totale {K.sum()*dth/1e3:.0f} MWh")
