"""Curve EL/FC solo sopra il carico minimo: forma, efficienza, errore della spezzata."""
import copy, numpy as np
from hytwin.simulation.scenario import Scenario
from hytwin.network.network_twin import NetworkTwin
from hytwin.models import ElectrolyzerModel, FuelCellModel
DT = 600.0
tw = NetworkTwin(Scenario.from_yaml("config/italy_network_large.yaml").topology(), seed=0)
ms = [n.model for gt in tw._sites.values() for n in gt._nodes.values()]
for kind, cls in (("el", ElectrolyzerModel), ("fc", FuelCellModel)):
    for m0 in {round(x._rated_kw): x for x in ms if isinstance(x, cls)}.values():
        m = copy.deepcopy(m0); m._T_op = 15 + 273.15
        P = np.linspace(m._min_load * m._rated_kw, m._rated_kw, 200)
        h = np.array([m._power_to_h2(p, DT) if kind == "el" else m._power_to_h2_demand(p, DT)[0] for p in P])
        d2 = np.diff(h, 2); shape = "concava" if np.all(d2 <= 1e-9) else "convessa" if np.all(d2 >= -1e-9) else f"mista (curvatura di segno opposto nel {np.mean(d2 > 0 if kind=='el' else d2 < 0):.0%} dei punti, max {np.abs(d2).max():.1e})"
        kwh_kg = P / (h / DT * 3600)
        out = []
        for n in (1, 2, 3, 4, 6):
            bp = np.linspace(P[0], P[-1], n + 1); a = np.interp(P, bp, np.interp(bp, P, h))
            out.append(f"{n} seg {np.abs(a - h).max() / h[-1]:.2%}")
        print(f"{kind} {m._rated_kw:.0f} kW: kWh/kg da {kwh_kg[0]:.0f} (carico min) a {kwh_kg[len(P)//2]:.0f} (metà) a {kwh_kg[-1]:.0f} (pieno); forma {shape}; errore max spezzata: {', '.join(out)}")
