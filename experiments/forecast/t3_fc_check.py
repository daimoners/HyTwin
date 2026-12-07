"""Punto 3, passo 3: qualità e utilità delle previsioni per sito, costo in tempo (rete grande).
Episodi di 4 giorni, azioni a zero (niente DR: carico osservato = carico previsto). Previsioni emesse fra il giorno 1 e 2,
confrontate con quello che succede davvero (valori dell'ambiente, rinnovabili comprese dei sensori)."""
import time, numpy as np
from multiprocessing import Pool
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv, FORECAST_WINDOWS_H
topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
W = [(int(a * 6), int(b * 6)) for a, b in FORECAST_WINDOWS_H]; T0, T1, N = 144, 288, 576
VARS = ["rinnovabili", "carico", "prezzo"]

def run(seed):
    out = {}
    for mode in ("perfect", "noisy"):
        env = NetworkH2GridEnv(topo, episode_steps=N, forecast=mode); obs, _ = env.reset(seed=seed); n = len(env.site_ids)
        fc, real = [], []
        for t in range(N):
            fc.append(obs[-9 * n:].reshape(n, 3, 3))
            obs, _, _, _, info = env.step(np.zeros(env.action_space.shape, np.float32))
            nodes = info["network_state"].nodes
            real.append([[nodes[s].renewable_kw / env._renew_ref[s], nodes[s].load_kw / env._load_ref[s], nodes[s].price_eur_kwh / 0.5] for s in env.site_ids])
        fc, real = np.array(fc), np.array(real)               # (t, site, win, var), (t, site, var)
        f = np.array([fc[t] for t in range(T0, T1)])
        r = np.array([[real[t + a:t + b].mean(0) for a, b in W] for t in range(T0, T1)]).transpose(0, 2, 1, 3)
        pers = np.array([real[t - 144:t].mean(0) for t in range(T0, T1)])  # media delle ultime 24 h
        out[mode] = (f, r, pers)
    return out

def r2(p, y): return 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()

if __name__ == "__main__":
    with Pool(15) as p:
        res = p.map(run, range(500, 515))
    for mode in ("perfect", "noisy"):
        f = np.concatenate([x[mode][0] for x in res]); r = np.concatenate([x[mode][1] for x in res]); pers = np.concatenate([x[mode][2] for x in res])
        print(f"\n== previsioni {mode} (15 episodi × 144 istanti × {f.shape[1]} siti) ==")
        print(f"{'':12s}" + "".join(f"{f'{a}-{b} h':>26s}" for a, b in FORECAST_WINDOWS_H))
        for v, nm in enumerate(VARS):
            cells = []
            for w in range(3):
                y, p_, q = r[:, :, w, v], f[:, :, w, v], pers[:, :, v]
                cells.append(f"err {np.abs(p_ - y).mean() / y.mean():5.1%} R² {r2(p_, y):5.2f} (pers {r2(q, y):5.2f})")
            print(f"{nm:12s}" + "".join(f"{c:>26s}" for c in cells))
    # variabilità da un giorno all'altro (energia rinnovabile giornaliera per sito)
    r = np.concatenate([x["perfect"][1] for x in res])
    # costo in tempo
    for mode in ("none", "noisy"):
        env = NetworkH2GridEnv(topo, forecast=mode); env.reset(seed=1); t0 = time.time(); z = np.zeros(env.action_space.shape, np.float32)
        for ep in range(5):
            env.reset()
            for _ in range(144): env.step(z)
        print(f"tempo 5 episodi da 1 giorno, forecast={mode}: {time.time() - t0:.2f} s")
