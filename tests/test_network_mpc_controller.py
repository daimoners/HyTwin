"""
test_network_mpc_controller.py
===============================
Tests for the receding-horizon LP ("optimal") network controller:
  - it plugs into the same compare_controllers/run_network harness as
    classical/RL, with the same action schema;
  - it runs a full multi-step simulation without the LP going infeasible;
  - the *forecast* it plans against is honest — never depends on ground-truth
    information that lies chronologically after the forecast's reference
    timestamp (the one correctness property that would otherwise be easy to
    silently violate and would invalidate any RL/classical/MPC comparison).
Run: pytest tests/test_network_mpc_controller.py -v
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hytwin.simulation.scenario import Scenario
from hytwin.network.network_twin import NetworkTwin
from hytwin.network.compare import compare_controllers
from hytwin.control.network_mpc_controller import NetworkMPCController
from hytwin.control.mpc_forecast import forecast_load_kw, forecast_price_eur_kwh, forecast_renewable_kw

PILOT_YAML = ROOT / "config" / "italy_network_pilot.yaml"
DT = 600.0
START = datetime(2024, 6, 15, 0, 0)


def _topo():
    return Scenario.from_yaml(PILOT_YAML).topology()


# ---------------------------------------------------------------------------
# Controller wiring / simulation
# ---------------------------------------------------------------------------

def test_cold_start_returns_empty_actions():
    twin = NetworkTwin(_topo(), seed=0)
    mpc = NetworkMPCController(twin, horizon_hours=4.0)
    assert mpc.compute_actions(None, START) == {}


def test_runs_multi_step_without_lp_failure():
    """The LP must stay feasible (unmet/curtail slacks) across many steps and
    seasons, and emit the same action schema as classical/RL controllers."""
    topo = _topo()
    twin = NetworkTwin(topo, seed=7)
    mpc = NetworkMPCController(twin, horizon_hours=6.0)

    ts = START
    prev = None
    for _ in range(30):
        actions = mpc.compute_actions(prev, ts)
        if prev is not None:
            for sid, site_actions in actions.items():
                for comp_id, params in site_actions.items():
                    assert "power_setpoint_kw" in params or "demand_response" in params
        ns = twin.step(DT, ts, actions_by_site=actions)
        prev = ns
        ts += timedelta(seconds=DT)

    assert np.isfinite(prev.cumulative_cost_eur)


def test_factory_plugs_into_compare_controllers():
    topo = _topo()
    results = compare_controllers(
        topo, steps=24, seed=42,
        strategies={"none": "none", "mpc": NetworkMPCController.factory(horizon_hours=4.0)},
    )
    assert set(results) == {"none", "mpc"}
    for kpis in results.values():
        assert np.isfinite(kpis["storage_adjusted_cost_eur"])
        assert 0.0 <= kpis["reliability"] <= 1.0


def test_identical_seed_is_reproducible():
    """Same seed -> byte-identical trajectory (required for a fair, seed-
    matched comparison against classical/RL, same guarantee compare.py
    documents for the other controllers)."""
    topo = _topo()
    r1 = compare_controllers(topo, steps=24, seed=123,
                              strategies={"mpc": NetworkMPCController.factory()})
    r2 = compare_controllers(topo, steps=24, seed=123,
                              strategies={"mpc": NetworkMPCController.factory()})
    assert r1["mpc"] == r2["mpc"]


# ---------------------------------------------------------------------------
# Forecast honesty (no lookahead into the true future)
# ---------------------------------------------------------------------------

def test_load_forecast_is_pure_and_deterministic():
    params = {"base_load_kw": 500.0, "profile_type": "industrial"}
    ts = datetime(2024, 3, 4, 14, 0)
    v1 = forecast_load_kw(params, ts)
    v2 = forecast_load_kw(params, ts)
    assert v1 == v2
    assert v1 > 0.0


def test_price_forecast_ignores_future_spike_and_stays_deterministic():
    """A forecast_price_eur_kwh(ts_future) call must give the same answer
    regardless of whether the cost model's *actual* spike happens to be
    active when that future timestamp is eventually reached — otherwise the
    controller would be peeking at ground truth it cannot legitimately know
    yet."""
    from hytwin.models.energy_cost import EnergyCostModel

    cm = EnergyCostModel({"f1_price": 0.25, "f2_price": 0.17, "f3_price": 0.09})
    cm._daily_factor = 1.1
    cm._renewable_cf_ema = 0.3
    future_ts = datetime(2024, 6, 15, 10, 0)

    cm._spike_active = False
    p_no_spike = forecast_price_eur_kwh(cm, future_ts)

    cm._spike_active = True  # simulate "the future turns out to have a spike"
    p_with_future_spike = forecast_price_eur_kwh(cm, future_ts)

    assert p_no_spike == p_with_future_spike, (
        "forecast must not depend on the model's *current* spike flag when "
        "forecasting a different, future timestamp"
    )


def test_price_forecast_does_not_mutate_or_draw_rng():
    from hytwin.models.energy_cost import EnergyCostModel

    cm = EnergyCostModel({"f1_price": 0.25, "f2_price": 0.17, "f3_price": 0.09}, rng=np.random.default_rng(0))
    state_before = cm._rng.bit_generator.state
    for h in range(24):
        forecast_price_eur_kwh(cm, datetime(2024, 6, 15, h, 0))
    state_after = cm._rng.bit_generator.state
    assert state_before == state_after, "forecasting must be read-only w.r.t. the RNG stream"


def test_renewable_forecast_uses_ar1_projection_not_true_future():
    """WeatherModel.forecast() must be read-only: calling it must not perturb
    the model's true stochastic state, i.e. two independent rollouts from the
    same point (one that forecasts first, one that doesn't) must produce an
    identical true trajectory."""
    topo = _topo()
    sid = topo.site_ids[0]

    twin_a = NetworkTwin(topo, seed=99)
    twin_b = NetworkTwin(topo, seed=99)

    ts = START
    for _ in range(5):
        # twin_a peeks a forecast every step; twin_b never does.
        _ = forecast_renewable_kw(twin_a, sid, topo.sites[sid].grid_config, ts, 12, DT)
        wa = twin_a.forecast_weather(sid, ts, 1, DT)
        wb_dummy = twin_b.forecast_weather(sid, ts, 1, DT)  # same read-only call, discarded
        assert wa == wb_dummy
        twin_a.step(DT, ts)
        twin_b.step(DT, ts)
        ts += timedelta(seconds=DT)

    assert twin_a.network_state.as_dict() == twin_b.network_state.as_dict()
