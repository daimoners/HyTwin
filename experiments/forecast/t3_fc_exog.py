"""Punto 3, passo 1: rinnovabili, carico (prima della DR) e prezzo dipendono dalle azioni?
Due ambienti con lo stesso seed, azioni diverse (tutto spento vs casuali): confronto per sito. E costo di un 'gemello ombra'."""
import time, numpy as np
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()

def run(policy, seed=7, steps=288):
    env = NetworkH2GridEnv(topo, episode_steps=steps); env.reset(seed=seed); rng = np.random.default_rng(1)
    out = []; t0 = time.time()
    for _ in range(steps):
        a = np.zeros(env.action_space.shape, np.float32) if policy == "zero" else rng.uniform(0, 1, env.action_space.shape).astype(np.float32) * np.array([k != "dr" for _, k in env._act_slots], np.float32)
        _, _, _, _, info = env.step(a); ns = info["network_state"]
        out.append([(n.renewable_kw, n.load_kw, n.price_eur_kwh) for s, n in sorted(ns.nodes.items())])
    return np.array(out), time.time() - t0

z, tz = run("zero"); r, tr = run("rand")
for j, nm in enumerate(["rinnovabili", "carico (dopo DR)", "prezzo"]):
    print(f"{nm:18s} max differenza assoluta: {np.abs(z[..., j] - r[..., j]).max():.6g}")
print(f"tempo 288 step: {tz:.1f} s (zero), {tr:.1f} s (casuali)")
