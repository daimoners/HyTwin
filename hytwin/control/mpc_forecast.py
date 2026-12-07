"""
MPC Forecast Helpers
=====================
Honest, no-lookahead forecasts for :class:`NetworkMPCController`. "Honest"
means every quantity here is derivable from information already knowable at
decision time — no peeking at the ground-truth future draws the deterministic,
seeded simulation happens to have queued up. Each forecast either:

  (a) recomputes a DETERMINISTIC component of a stochastic model (e.g. the
      load profile's diurnal/seasonal/weekday shape, or the price model's
      F1/F2/F3 time-of-use schedule) while explicitly dropping its genuinely
      unpredictable part (Gaussian noise around the load shape has zero mean
      so dropping it is the unbiased forecast; a future price *spike* is
      dropped because real spikes are not known in advance either), or
  (b) projects a slowly-varying stochastic quantity forward via AR(1) decay
      toward its climatological mean from the CURRENTLY KNOWN value (wind
      speed, cloud cover — via ``WeatherModel.forecast``), or
  (c) persists a currently-known, slowly-changing quantity unchanged over the
      horizon (the price model's today's daily random factor, its EMA of
      renewable favourability, and grid availability) — a legitimate
      nowcast-persistence forecast, not a future lookup.

A correctness test (``tests/test_network_mpc_controller.py``) checks that
none of these functions' outputs depend on RNG draws that happen chronologically
after the forecast's reference timestamp.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, Optional

from ..models.energy_cost import _is_italian_holiday
from ..models.energy_load import _diurnal_profile, _WEEKEND_FACTORS


def forecast_load_kw(load_params: Dict[str, Any], ts: datetime) -> float:
    """Deterministic component of :class:`EnergyLoadModel`'s profile (no
    Gaussian noise, no demand-response — DR is the MPC's own decision
    variable, applied on top of this baseline)."""
    base_kw = float(load_params["base_load_kw"])
    profile = str(load_params.get("profile_type", "residential"))
    seasonal_amp = float(load_params.get("seasonal_amplitude", 0.10))
    default_ac = {"commercial": 0.12, "residential": 0.05, "industrial": 0.0}.get(profile, 0.0)
    summer_ac_amp = float(load_params.get("summer_ac_amplitude", default_ac))
    weekday_sensitive = bool(load_params.get("weekday_sensitive", True))
    august_shutdown = bool(load_params.get("august_shutdown", profile == "industrial"))
    august_shutdown_factor = float(load_params.get("august_shutdown_factor", 0.35))

    hour = ts.hour + ts.minute / 60.0
    doy = ts.timetuple().tm_yday

    seasonal = (
        1.0
        + seasonal_amp * math.cos(2 * math.pi * (doy - 15) / 365)
        + summer_ac_amp * max(0.0, math.cos(2 * math.pi * (doy - 205) / 365))
    )

    weekend_factor = 1.0
    if weekday_sensitive:
        dow = ts.weekday()
        factors = _WEEKEND_FACTORS.get(profile, _WEEKEND_FACTORS["residential"])
        if dow == 6 or _is_italian_holiday(ts):
            weekend_factor = factors["sun"]
        elif dow == 5:
            weekend_factor = factors["sat"]

    august_factor = 1.0
    if august_shutdown and 213 <= doy <= 231:
        august_factor = august_shutdown_factor

    diurnal = _diurnal_profile(hour, profile)
    return max(0.0, base_kw * diurnal * seasonal * weekend_factor * august_factor)


def forecast_price_eur_kwh(cost_model: Optional[Any], ts: datetime) -> float:
    """
    Deterministic F1/F2/F3 time-of-use schedule (re-evaluated for ``ts``, so a
    horizon crossing midnight/a holiday boundary is still classified
    correctly — unlike ``cost_model``'s own per-day cache), persisting the
    model's currently-known daily random factor and renewable-favourability
    EMA, and dropping the price-spike term (genuinely unpredictable).
    """
    if cost_model is None:
        return 0.15
    wd, h = ts.weekday(), ts.hour
    if wd == 6 or _is_italian_holiday(ts):
        base = cost_model._f3
    elif wd < 5:
        if 8 <= h < 19:
            base = cost_model._f1
        elif 7 <= h < 8 or 19 <= h < 23:
            base = cost_model._f2
        else:
            base = cost_model._f3
    else:  # Saturday
        base = cost_model._f2 if 7 <= h < 23 else cost_model._f3

    seasonal = cost_model._seasonal_factor(ts)
    merit_order = 1.0 - cost_model._merit_order_gain * cost_model._renewable_cf_ema
    return round(base * seasonal * cost_model._daily_factor * merit_order, 4)


def _wind_power_kw(v_ms: float, wt_params: Dict[str, Any]) -> float:
    """Piecewise-linear wind power-curve approximation (internal MPC model
    only — the simulated turbine keeps its own Cp/TSR physics)."""
    rated = float(wt_params["rated_power_kw"])
    v_in = float(wt_params.get("v_cut_in", 3.0))
    v_r = float(wt_params.get("v_rated", 12.0))
    v_out = float(wt_params.get("v_cut_out", 25.0))
    if v_ms < v_in or v_ms >= v_out:
        return 0.0
    if v_ms < v_r:
        return rated * (v_ms - v_in) / max(1e-6, v_r - v_in)
    return rated


def _pv_power_kw(ghi_wm2: float, pv_params: Dict[str, Any]) -> float:
    """Linear GHI-to-power approximation (internal MPC model only)."""
    rated = float(pv_params["rated_power_kw"])
    return rated * max(0.0, min(1.0, ghi_wm2 / 1000.0))


def forecast_renewable_kw(
    network_twin: Any, site_id: str, grid_config: Dict[str, Any],
    ts: datetime, n_steps: int, dt_seconds: float,
) -> List[float]:
    """Per-step site renewable power forecast [kW] (wind + PV), built from
    ``NetworkTwin.forecast_weather`` (honest AR(1)/clear-sky projection)
    combined with a simplified, linear power-curve model."""
    wt_specs = grid_config.get("wind_turbines", [])
    pv_specs = grid_config.get("pv_arrays", [])
    if not wt_specs and not pv_specs:
        return [0.0] * n_steps
    points = network_twin.forecast_weather(site_id, ts, n_steps, dt_seconds)
    out = []
    for pt in points:
        wind_kw = sum(_wind_power_kw(pt["wind_speed_ms"], wt["params"]) for wt in wt_specs)
        pv_kw = sum(_pv_power_kw(pt["ghi_wm2"], pv["params"]) for pv in pv_specs)
        out.append(wind_kw + pv_kw)
    return out
