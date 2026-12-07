"""LP passo 1: parametri delle reti e curve di elettrolizzatore / fuel cell (quanto sono lineari)."""
import copy, json, numpy as np
from hytwin.simulation.scenario import Scenario
from hytwin.network.network_twin import NetworkTwin
from hytwin.network.topology import LinkType
from hytwin.models import ElectrolyzerModel, FuelCellModel, HydrogenTankModel, EnergyLoadModel, PhotovoltaicModel, WindTurbineModel
DT = 600.0

def curve(model, kind, T):
    m = copy.deepcopy(model); m._T_op = T + 273.15
    P = np.linspace(0, m._rated_kw, 101)
    if kind == "el":
        h = np.array([m._power_to_h2(p, DT) for p in P])
    else:
        h = np.array([m._power_to_h2_demand(p, DT)[0] for p in P])
    return P, h

def pwl_err(P, h, nseg, convex):
    """Spezzata per interpolazione su nseg segmenti (sopra il carico minimo). Errore massimo e medio relativo all'H2 a piena potenza."""
    bp = np.linspace(P[1], P[-1], nseg + 1)
    approx = np.interp(P[1:], bp, np.interp(bp, P, h))
    e = np.abs(approx - h[1:]) / h[-1]
    d2 = np.diff(h[1:], 2)
    shape = "convessa" if np.all(d2 >= -1e-9) else "concava" if np.all(d2 <= 1e-9) else "mista"
    return e.max(), e.mean(), shape

for net in ("pilot", "large"):
    topo = Scenario.from_yaml(f"config/italy_network_{net}.yaml").topology()
    tw = NetworkTwin(topo, seed=0)
    print(f"\n######## rete {net}: {len(topo.site_ids)} siti, {len(topo.links)} collegamenti ########")
    for sid, gt in tw._sites.items():
        ms = [n.model for n in gt._nodes.values()]
        el = [m for m in ms if isinstance(m, ElectrolyzerModel)]; fc = [m for m in ms if isinstance(m, FuelCellModel)]
        tk = tw._tanks_by_site[sid]; ld = [m for m in ms if isinstance(m, EnergyLoadModel)]
        ren = sum(m._rated_kw if hasattr(m, "_rated_kw") else 0 for m in ms if isinstance(m, (PhotovoltaicModel, WindTurbineModel)))
        gi = tw._grid_info[sid]
        print(f"{sid:10s} EL {[ (round(m._rated_kw), m._min_load, m._ramp_rate) for m in el]} FC {[ (round(m._rated_kw), m._min_load, m._ramp_rate) for m in fc]} "
              f"serbatoi {[ (round(t.max_capacity_kg), round(t.soc,2), round(t._max_in*DT,1), round(t._max_out*DT,1), t._boiloff_day) for t in tk]} "
              f"carico base {[round(m._base_kw) for m in ld]} DR max {[m._dr_factor for m in ld]} rinnovabili ~{round(ren)} kW "
              f"rete imp {gi['max_import_kw']:.0f} exp {gi['max_export_kw']:.0f} CO2 {gi['carbon_factor']} "
              f"vendita {getattr(gt._cost_model, '_sell_ratio', None)} guasti rete/giorno {[g.params.get('outage_rate_per_day', 0.1) for g in tw._grid_conn_by_site[sid]]}")
    for l in (topo.links.values() if isinstance(topo.links, dict) else topo.links):
        if l.link_type == LinkType.H2_PIPELINE:
            p = tw._pipe_models[l.id]
            print(f"  tubo {l.from_site}->{l.to_site}: max {p._max_flow_kg_h} kg/h, ritardo {round(p._delay_s/DT)} step, compressore {p._compressor_spec} kWh/kg, linepack {p._linepack_cap} kg, bidir {p._bidirectional}")
        else:
            m = tw._line_models[l.id]
            print(f"  linea {l.from_site}-{l.to_site}: max {m._max_kw:.0f} kW, perdita {m._loss_fraction:.3f}, bidir {m._bidirectional}, guasti/giorno {m._outage_rate}")

# curve: un elettrolizzatore e una fuel cell (rete grande), a 3 temperature
topo = Scenario.from_yaml("config/italy_network_large.yaml").topology(); tw = NetworkTwin(topo, seed=0)
ms = [n.model for gt in tw._sites.values() for n in gt._nodes.values()]
for kind, cls in (("el", ElectrolyzerModel), ("fc", FuelCellModel)):
    m = next(x for x in ms if isinstance(x, cls))
    print(f"\n== curva {kind} ({m._rated_kw:.0f} kW): kg H2 per step di 10 min")
    for T in (0, 15, 30, 60):
        P, h = curve(m, kind, T)
        eff = (h[-1] / DT * 3600) / m._rated_kw   # kg/kWh a piena potenza
        half = (h[50] / DT * 3600) / P[50]
        errs = [pwl_err(P, h, n, kind == "fc") for n in (1, 2, 4, 8)]
        print(f"  T={T:2d}°C: piena potenza {h[-1]:.3f} kg ({eff*1000:.2f} g/kWh), a metà {half*1000:.2f} g/kWh, forma {errs[0][2]}; "
              + "errore max/medio della spezzata " + ", ".join(f"{n} seg {e[0]:.1%}/{e[1]:.1%}" for n, e in zip((1, 2, 4, 8), errs)))
