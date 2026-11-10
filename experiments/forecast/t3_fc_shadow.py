"""Punto 3, passo 1: 'gemello ombra' leggero = copia di meteo, prezzi, carichi, PV ed eolico, fatti avanzare da soli.
Verifica: riproduce le serie dell'ambiente vero? Quanto costa rispetto a uno step completo?"""
import copy, time, numpy as np
from datetime import timedelta
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.models.photovoltaic import PhotovoltaicModel
from hytwin.models.wind_turbine import WindTurbineModel
from hytwin.models.energy_load import EnergyLoadModel


class ExogShadow:
    def __init__(self, twin):
        self.weather = copy.deepcopy(twin._weather)
        self.sites = {}
        for sid, gt in twin._sites.items():
            ms = [n.model for n in gt._nodes.values() if isinstance(n.model, (PhotovoltaicModel, WindTurbineModel, EnergyLoadModel))]
            self.sites[sid] = (copy.deepcopy(gt._cost_model), copy.deepcopy(ms))

    def step(self, dt, ts):
        w = self.weather.step(ts); out = {}
        for sid, (cost, ms) in self.sites.items():
            wx = w[sid]
            if cost is not None:
                cf = 0.5 * min(1.0, max(0.0, wx.get("ghi_wm2", 0.0)) / 850.0) + 0.5 * min(1.0, max(0.0, wx.get("wind_speed_ms", 0.0)) / 11.0)
                cost.step(ts, dt, renewable_cf=cf)
            price = cost.get_buy_price(ts) if cost is not None else 0.15
            ren = load = 0.0
            ctx = dict(wx); ctx["timestamp"] = ts
            for m in ms:
                v = m.step(dt, dict(ctx)).values
                if isinstance(m, PhotovoltaicModel): ren += v.get("power_ac_kw", 0.0)
                elif isinstance(m, WindTurbineModel): ren += v.get("power_kw", 0.0)
                else: load += v.get("load_kw", 0.0)
            out[sid] = (ren, load, price)
        return out


if __name__ == "__main__":
    import sys, functools, hytwin.rl.network_environment as ne
    if "nosens" in sys.argv: ne.NetworkTwin = functools.partial(ne.NetworkTwin, enable_sensors=False)
    topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
    N = 288
    env = NetworkH2GridEnv(topo, episode_steps=N); env.reset(seed=11)
    t0 = time.time(); sh = ExogShadow(env._twin); tcopy = time.time() - t0
    ts0, dt = env._ts, env._dt if hasattr(env, "_dt") else 600.0
    t0 = time.time(); pred = [sh.step(dt, ts0 + timedelta(seconds=dt * k)) for k in range(N)]; tsh = time.time() - t0
    true = []; t0 = time.time()
    for _ in range(N):
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape, np.float32)); true.append(info["network_state"].nodes)
    tfull = time.time() - t0
    sids = sorted(pred[0])
    for j, nm in enumerate(["rinnovabili", "carico", "prezzo"]):
        f = [("renewable_kw", "load_kw", "price_eur_kwh")[j]]
        d = max(abs(pred[k][s][j] - getattr(true[k][s], f[0])) for k in range(N) for s in sids)
        print(f"{nm:12s} max differenza ombra - vero: {d:.3g}")
    print(f"copia {tcopy*1000:.0f} ms | {N} step ombra {tsh:.2f} s | {N} step completi {tfull:.2f} s | rapporto {tsh/tfull:.0%}")
    d = np.array([[pred[k][s][0] - true[k][s].renewable_kw for s in sids] for k in range(N)])
    r = np.array([[true[k][s].renewable_kw for s in sids] for k in range(N)])
    print("quota step con differenza > 1 kW:", np.mean(np.abs(d) > 1).round(3), "| errore medio relativo:", (np.abs(d).sum() / r.sum()).round(4))
    k, s = np.unravel_index(np.abs(d).argmax(), d.shape); print("peggior caso: step", k, "sito", sids[s], "ombra", round(pred[k][sids[s]][0]), "vero", round(r[k, s]))
    print("sensori attivi:", bool(env._twin._sensor_mgrs))
