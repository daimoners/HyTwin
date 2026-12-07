"""
Network MPC Controller
=======================
An optimisation-based ("optimal") network controller — a third control
METHOD alongside the rule-based :class:`NetworkClassicalController` and the
learned :class:`~hytwin.control.network_rl_controller.NetworkRLController`,
so the RL-vs-classical comparison can also be made against a receding-horizon
optimiser rather than only hand-tuned rules.

Scope (deliberate): this controller has EXACTLY the same control authority
as classical and RL — per-site electrolyzer / fuel-cell / demand-response
setpoints only. Inter-node H2/electric transfers and the national-grid slack
stay resolved by :mod:`hytwin.network.dispatch`, unchanged, for every
controller. This isolates the comparison to "control method" rather than
conflating it with a different (larger) control authority a full network-wide
optimiser would need — see ``dispatch.py``'s own docstring: replacing the
greedy dispatch itself is a separate, larger item, not attempted here.

Method: at every step, solve one per-site receding-horizon LP (``scipy.
optimize.linprog``) over a forecast horizon built from
:mod:`hytwin.control.mpc_forecast` (honest, no-lookahead), using a linearised
internal model of the electrolyzer/fuel-cell (constant kg/kWh efficiencies —
the *simulated* plant keeps its full nonlinear physics; only the optimiser's
planning model is simplified, standard MPC practice). Only the first step of
each horizon's solution is applied (receding-horizon control); the LP is
re-solved from scratch next step with fresh forecasts and the true resulting
state, so a wrong forecast self-corrects rather than compounding.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.optimize import linprog

from .mpc_forecast import forecast_load_kw, forecast_price_eur_kwh, forecast_renewable_kw
from ..models import HydrogenTankModel, GridConnectionModel
from ..network.dispatch import site_capacity_kg

# Linearised device efficiencies for the optimiser's INTERNAL model only
# (literature-typical PEM values; the simulated plant uses its own full
# Butler-Volmer / polarisation-curve physics regardless of these constants).
DEFAULT_ETA_EL_KG_PER_KWH = 1.0 / 55.0   # ~55 kWh consumed per kg H2 (HHV basis, incl. BoP)
DEFAULT_ETA_FC_KWH_PER_KG = 16.5          # ~50% electrical efficiency of H2 HHV (33.3 kWh/kg)


class NetworkMPCController:
    """Receding-horizon LP ('optimal') controller — same interface/authority
    as :class:`NetworkClassicalController` and :class:`NetworkRLController`."""

    name = "NetworkMPCController"

    def __init__(
        self,
        network_twin: Any,
        horizon_hours: float = 6.0,
        soc_min: float = 0.05,
        soc_max: float = 0.97,
        h2_value_eur_per_kg: float = 4.0,
        unmet_penalty_eur_kwh: float = 5.0,
        co2_weight_eur_kg: float = 0.0,
        eta_el_kg_per_kwh: float = DEFAULT_ETA_EL_KG_PER_KWH,
        eta_fc_kwh_per_kg: float = DEFAULT_ETA_FC_KWH_PER_KG,
        dr_max_fraction: float = 0.20,
    ) -> None:
        self._twin = network_twin
        self._topo = network_twin.topology
        self._dt_seconds = 600.0
        self._dt_h = self._dt_seconds / 3600.0
        self._h = max(1, int(round(horizon_hours * 3600.0 / self._dt_seconds)))
        self._soc_min = soc_min
        self._soc_max = soc_max
        self._h2_value = h2_value_eur_per_kg
        self._unmet_penalty = unmet_penalty_eur_kwh
        self._co2_weight = co2_weight_eur_kg
        self._eta_el = eta_el_kg_per_kwh
        self._eta_fc = eta_fc_kwh_per_kg
        self._dr_max = dr_max_fraction

        # Static per-site aggregates (mirrors ClassicalController's own
        # config-driven setup for el/fc/grid; tank capacity comes from the
        # live model instances since it's a derived quantity, not a flat
        # config field).
        self._site: Dict[str, Dict[str, Any]] = {}
        for sid, spec in self._topo.sites.items():
            cfg = spec.grid_config
            el_ids = [(e["id"], float(e["params"]["rated_power_kw"])) for e in cfg.get("electrolyzers", [])]
            fc_ids = [(f["id"], float(f["params"]["rated_power_kw"])) for f in cfg.get("fuel_cells", [])]
            load_specs = cfg.get("loads", [])

            nodes = network_twin.site(sid).nodes
            tanks = [n.model for n in nodes.values() if isinstance(n.model, HydrogenTankModel)]
            gcs = [n.model for n in nodes.values() if isinstance(n.model, GridConnectionModel)]
            cap_kg = site_capacity_kg(tanks)
            max_import = sum(getattr(g, "max_import_kw", 0.0) for g in gcs) or 1.0e9
            max_export = sum(getattr(g, "max_export_kw", 0.0) for g in gcs)
            carbon = float(np.mean([g.params.get("grid_carbon_factor", 0.4) for g in gcs])) if gcs else 0.4

            self._site[sid] = {
                "el_ids": el_ids, "fc_ids": fc_ids, "load_specs": load_specs,
                "el_rated": sum(r for _, r in el_ids), "fc_rated": sum(r for _, r in fc_ids),
                "cap_kg": cap_kg, "max_import": max_import, "max_export": max_export,
                "carbon": carbon, "sell_ratio": float(spec.energy_cost.get("sell_ratio", 0.28)),
            }

    # ------------------------------------------------------------------
    @classmethod
    def from_network(cls, network_twin: Any, **kwargs: Any) -> "NetworkMPCController":
        return cls(network_twin, **kwargs)

    @classmethod
    def factory(cls, **kwargs: Any):
        """Return a ``factory(network_twin) -> controller`` for
        ``hytwin.network.compare.run_network``."""
        def _make(network_twin: Any) -> "NetworkMPCController":
            return cls.from_network(network_twin, **kwargs)
        return _make

    def reset(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def compute_actions(
        self, prev_state: Optional[Any], timestamp: datetime,
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        if prev_state is None:
            return {}
        actions_by_site: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for sid, info in self._site.items():
            node = prev_state.nodes.get(sid)
            if node is None:
                continue
            actions_by_site[sid] = self._solve_site(sid, info, node, timestamp)
        return actions_by_site

    # ------------------------------------------------------------------
    # Per-site receding-horizon LP
    # ------------------------------------------------------------------

    def _solve_site(self, sid: str, info: Dict[str, Any], node: Any, ts: datetime) -> Dict[str, Dict[str, Any]]:
        H = self._h
        cap_kg = info["cap_kg"]
        el_rated, fc_rated = info["el_rated"], info["fc_rated"]
        current_soc = float(np.clip(node.h2_soc, self._soc_min, self._soc_max)) if cap_kg > 0 else 0.0

        # ---- forecasts (honest, no-lookahead) ----
        cost_model = self._twin.site(sid).cost_model
        gen = forecast_renewable_kw(self._twin, sid, self._topo.sites[sid].grid_config, ts, H, self._dt_seconds)
        load = [sum(forecast_load_kw(ld["params"], ts + timedelta(seconds=(k + 1) * self._dt_seconds))
                     for ld in info["load_specs"])
                for k in range(H)]
        price_buy = [forecast_price_eur_kwh(cost_model, ts + timedelta(seconds=(k + 1) * self._dt_seconds))
                     for k in range(H)]
        price_sell = [p * info["sell_ratio"] for p in price_buy]
        # Persistence forecast for grid availability (honest: uses only the
        # currently-observed flag, no future lookup).
        max_import = info["max_import"] if node.grid_available else 0.0
        max_export = info["max_export"] if node.grid_available else 0.0

        # ---- variable layout: [el(H), fc(H), dr(H), imp(H), exp(H),
        #                        unmet(H), curtail(H), soc(H+1)] ----
        n = 8 * H + 1
        def idx_el(k): return k
        def idx_fc(k): return H + k
        def idx_dr(k): return 2 * H + k
        def idx_imp(k): return 3 * H + k
        def idx_exp(k): return 4 * H + k
        def idx_unmet(k): return 5 * H + k
        def idx_curtail(k): return 6 * H + k
        def idx_soc(k): return 7 * H + k  # k = 0..H

        c = np.zeros(n)
        for k in range(H):
            c[idx_imp(k)] = self._dt_h * (price_buy[k] + self._co2_weight * info["carbon"])
            c[idx_exp(k)] = -self._dt_h * price_sell[k]
            c[idx_unmet(k)] = self._dt_h * self._unmet_penalty
        c[idx_soc(H)] = -self._h2_value * cap_kg  # terminal storage credit

        bounds = [(0.0, None)] * n
        for k in range(H):
            bounds[idx_el(k)] = (0.0, el_rated if cap_kg > 0 else 0.0)
            bounds[idx_fc(k)] = (0.0, fc_rated if cap_kg > 0 else 0.0)
            bounds[idx_dr(k)] = (0.0, self._dr_max * load[k])
            bounds[idx_imp(k)] = (0.0, max_import)
            bounds[idx_exp(k)] = (0.0, max_export)
        for k in range(1, H + 1):
            bounds[idx_soc(k)] = (self._soc_min, self._soc_max) if cap_kg > 0 else (0.0, 0.0)
        bounds[idx_soc(0)] = (current_soc, current_soc)

        # ---- equality constraints ----
        rows: List[np.ndarray] = []
        rhs: List[float] = []
        for k in range(H):
            row = np.zeros(n)
            row[idx_el(k)] = 1.0
            row[idx_exp(k)] = 1.0
            row[idx_curtail(k)] = 1.0
            row[idx_fc(k)] = -1.0
            row[idx_imp(k)] = -1.0
            row[idx_unmet(k)] = -1.0
            row[idx_dr(k)] = -1.0
            rows.append(row)
            rhs.append(gen[k] - load[k])

            row2 = np.zeros(n)
            row2[idx_soc(k + 1)] = cap_kg
            row2[idx_soc(k)] = -cap_kg
            row2[idx_el(k)] = -self._eta_el * self._dt_h
            row2[idx_fc(k)] = self._dt_h / self._eta_fc
            rows.append(row2)
            rhs.append(0.0)

        A_eq = np.array(rows)
        b_eq = np.array(rhs)

        result = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        actions: Dict[str, Dict[str, Any]] = {}
        if not result.success:
            # Should not happen — unmet/curtail slacks keep the LP always
            # feasible — but fail safe to naive (empty) actions rather than
            # crash the simulation on an unexpected solver issue.
            return actions

        x = result.x
        el0 = float(x[idx_el(0)])
        fc0 = float(x[idx_fc(0)])
        dr0 = float(x[idx_dr(0)]) / max(1e-9, load[0]) if load[0] > 0 else 0.0

        for eid, rated in info["el_ids"]:
            share = (rated / el_rated) if el_rated > 0 else 0.0
            actions[eid] = {"power_setpoint_kw": el0 * share}
        for fid, rated in info["fc_ids"]:
            share = (rated / fc_rated) if fc_rated > 0 else 0.0
            actions[fid] = {"power_setpoint_kw": fc0 * share}
        for ld in info["load_specs"]:
            actions[ld["id"]] = {"demand_response": float(np.clip(dr0, 0.0, self._dr_max))}
        return actions
