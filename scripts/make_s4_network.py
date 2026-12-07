"""
make_s4_network.py
===================
Generates the S4 (4th complexity tier) network scenario: extends the S3
network (7 Italian sites, 13 links, config/italy_network_large.yaml) to 13
sites and 27 links, adding two producer sites, a second balancing hub, and
three consumer sites, following the same role-based component-sizing logic
already used for S1/S2/S3. The 7 existing S3 sites and their 13 links are
copied UNCHANGED, so the S1->S2->S3->S4 progression is nested (each tier a
structural superset of the previous), keeping the complexity-scaling
comparison clean.

This is the same scenario used in the HYTWIN RL-vs-classical paper's S4
extension (13 sites/27 links), reproduced here inside the 2.0 repo so the
training/evaluation campaign can be run standalone on this machine.

Usage:  python scripts/make_s4_network.py
"""
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "config" / "italy_network_s4_metanetwork.yaml"

with open(REPO / "config" / "italy_network_large.yaml") as f:
    cfg = yaml.safe_load(f)
cfg["name"] = "italy_h2_network_s4_13node"


def _wt(sid, i, kw, alt):
    return {"id": f"{sid}_wt{i}", "params": {"rotor_diameter_m": 80, "hub_height_m": 82,
            "rated_power_kw": kw, "v_cut_in": 3, "v_rated": 12, "v_cut_out": 25,
            "efficiency_gen": 0.94, "altitude_m": alt, "turbulence_intensity": 0.08}}

def _pv(sid, i, kw, tilt=28):
    return {"id": f"{sid}_pv{i}", "params": {"n_panels": int(kw * 2), "panel_area_m2": 1.96,
            "eta_stc": 0.205, "temp_coeff_pmax": -0.0038, "noct_c": 45, "rated_power_kw": kw,
            "soiling_loss": 0.03, "degradation_per_year": 0.005, "tilt_deg": tilt, "azimuth_deg": 180}}

def _el(sid, i, kw):
    return {"id": f"{sid}_el{i}", "params": {"rated_power_kw": kw, "n_cells": 100, "cell_area_cm2": 400,
            "membrane_resistance_ohm_cm2": 0.16, "temperature_c": 65, "min_load_fraction": 0.05, "ramp_rate_kw_s": 5}}

def _fc(sid, i, kw):
    return {"id": f"{sid}_fc{i}", "params": {"rated_power_kw": kw, "n_cells": 300, "cell_area_cm2": 1900,
            "membrane_resistance_ohm_cm2": 0.12, "temperature_c": 65, "h2_utilisation": 0.80,
            "min_load_fraction": 0.10, "ramp_rate_kw_s": 2.5}}

def _tk(sid, i, m3, soc=0.5):
    return {"id": f"{sid}_tk{i}", "params": {"volume_m3": m3, "max_pressure_bar": 700, "min_pressure_bar": 10,
            "initial_soc": soc, "temperature_c": 20, "max_charge_rate_kg_s": 0.07,
            "max_discharge_rate_kg_s": 0.06, "boiloff_rate_per_day": 0}}

def _load(sid, kw, profile, dr=0.15):
    return {"id": f"{sid}_load", "params": {"base_load_kw": kw, "profile_type": profile,
            "noise_std_fraction": 0.06, "seasonal_amplitude": 0.12, "demand_response_factor": dr}}

def _grid(sid, load_kw, imp_mult, exp_mult, avail, outh, outr, carbon):
    return {"id": f"{sid}_grid", "params": {"max_import_kw": round(load_kw * imp_mult), "max_export_kw": round(load_kw * exp_mult),
            "base_availability": avail, "outage_mean_h": outh, "outage_rate_per_day": outr,
            "ramp_rate_kw_s": 90, "grid_carbon_factor": carbon}}

def _weather(wk, wc, ac, cc, tm, ta):
    return {"weibull_k": wk, "weibull_c": wc, "autocorr_wind": ac, "cloud_cover_mean": cc,
            "temp_mean_c": tm, "temp_amplitude_c": ta}

def _cost(f1, f2, f3, pv, sv, sp, sm, sr):
    return {"f1_price": f1, "f2_price": f2, "f3_price": f3, "price_volatility": pv,
            "seasonal_amplitude": sv, "spike_prob_per_day": sp, "spike_multiplier": sm,
            "spike_duration_steps": 4, "sell_ratio": sr}


new_sites = [
    {"id": "palermo", "location": {"name": "Palermo", "lat": 38.12, "lon": 13.36, "alt_m": 14},
     "weather": _weather(2.1, 6.8, 0.91, 0.22, 19.0, 10.5), "energy_cost": _cost(0.23, 0.15, 0.08, 0.10, 0.20, 0.05, 3.0, 0.29),
     "grid": {"wind_turbines": [_wt("palermo", 1, 550, 14), _wt("palermo", 2, 550, 14)],
              "pv_arrays": [_pv("palermo", 1, 280), _pv("palermo", 2, 280)],
              "electrolyzers": [_el("palermo", 1, 280), _el("palermo", 2, 280)],
              "hydrogen_tanks": [_tk("palermo", 1, 13), _tk("palermo", 2, 13, 0.45)],
              "loads": [_load("palermo", 130, "commercial")],
              "grid_connections": [_grid("palermo", 130, 2.6, 2.0, 0.98, 2, 0.05, 0.33)]}},
    {"id": "potenza", "location": {"name": "Potenza", "lat": 40.64, "lon": 15.81, "alt_m": 819},
     "weather": _weather(2.0, 6.0, 0.90, 0.30, 13.5, 12.0), "energy_cost": _cost(0.24, 0.16, 0.08, 0.11, 0.21, 0.05, 3.1, 0.29),
     "grid": {"wind_turbines": [_wt("potenza", 1, 450, 819)],
              "pv_arrays": [_pv("potenza", 1, 200)],
              "electrolyzers": [_el("potenza", 1, 200)],
              "hydrogen_tanks": [_tk("potenza", 1, 10)],
              "loads": [_load("potenza", 90, "commercial")],
              "grid_connections": [_grid("potenza", 90, 2.6, 2.0, 0.98, 2, 0.05, 0.33)]}},
    {"id": "firenze", "location": {"name": "Firenze", "lat": 43.77, "lon": 11.26, "alt_m": 50},
     "weather": _weather(1.9, 5.2, 0.89, 0.36, 16.0, 10.5), "energy_cost": _cost(0.27, 0.18, 0.10, 0.11, 0.22, 0.06, 3.3, 0.28),
     "grid": {"wind_turbines": [_wt("firenze", 1, 450, 50)],
              "pv_arrays": [_pv("firenze", 1, 220, 30)],
              "electrolyzers": [_el("firenze", 1, 180)],
              "fuel_cells": [_fc("firenze", 1, 180), _fc("firenze", 2, 180)],
              "hydrogen_tanks": [_tk("firenze", 1, 11, 0.48), _tk("firenze", 2, 11, 0.48)],
              "loads": [_load("firenze", 400, "commercial", 0.18)],
              "grid_connections": [_grid("firenze", 400, 1.55, 0.45, 0.97, 2.5, 0.07, 0.37)]}},
    {"id": "torino", "location": {"name": "Torino", "lat": 45.07, "lon": 7.69, "alt_m": 239},
     "weather": _weather(1.7, 4.0, 0.92, 0.42, 13.0, 11.5), "energy_cost": _cost(0.29, 0.19, 0.11, 0.12, 0.23, 0.07, 3.5, 0.26),
     "grid": {"pv_arrays": [_pv("torino", 1, 180, 32)],
              "fuel_cells": [_fc("torino", 1, 220), _fc("torino", 2, 220)],
              "hydrogen_tanks": [_tk("torino", 1, 12, 0.52), _tk("torino", 2, 12, 0.5)],
              "loads": [_load("torino", 700, "industrial", 0.20)],
              "grid_connections": [_grid("torino", 700, 1.22, 0.17, 0.98, 2, 0.04, 0.40)]}},
    {"id": "genova", "location": {"name": "Genova", "lat": 44.41, "lon": 8.93, "alt_m": 19},
     "weather": _weather(2.0, 5.8, 0.91, 0.38, 16.0, 8.0), "energy_cost": _cost(0.28, 0.19, 0.10, 0.11, 0.22, 0.07, 3.5, 0.26),
     "grid": {"pv_arrays": [_pv("genova", 1, 150, 32)],
              "fuel_cells": [_fc("genova", 1, 180), _fc("genova", 2, 180)],
              "hydrogen_tanks": [_tk("genova", 1, 11, 0.52), _tk("genova", 2, 11, 0.5)],
              "loads": [_load("genova", 550, "industrial", 0.20)],
              "grid_connections": [_grid("genova", 550, 1.22, 0.17, 0.98, 2, 0.04, 0.40)]}},
    {"id": "venezia", "location": {"name": "Venezia", "lat": 45.44, "lon": 12.33, "alt_m": 2},
     "weather": _weather(1.9, 5.0, 0.90, 0.44, 14.5, 10.5), "energy_cost": _cost(0.29, 0.19, 0.11, 0.11, 0.23, 0.07, 3.5, 0.26),
     "grid": {"pv_arrays": [_pv("venezia", 1, 160, 32)],
              "fuel_cells": [_fc("venezia", 1, 190), _fc("venezia", 2, 190)],
              "hydrogen_tanks": [_tk("venezia", 1, 11, 0.52), _tk("venezia", 2, 11, 0.5)],
              "loads": [_load("venezia", 500, "commercial", 0.20)],
              "grid_connections": [_grid("venezia", 500, 1.22, 0.17, 0.98, 2, 0.04, 0.40)]}},
]
cfg["network"]["sites"].extend(new_sites)


def link(lid, ltype, frm, to, **params):
    return {"id": lid, "type": ltype, "from": frm, "to": to, "params": params}

new_links = [
    link("palermo_napoli_h2", "h2_pipeline", "palermo", "napoli", diameter_m=0.4, max_flow_kg_h=260, compressor_spec_kwh_per_kg=2.3, line_pack_capacity_kg=900),
    link("palermo_napoli_elec", "electric_line", "palermo", "napoli", max_power_mw=35, loss_per_1000km=0.06, bidirectional=True),
    link("potenza_napoli_h2", "h2_pipeline", "potenza", "napoli", diameter_m=0.35, max_flow_kg_h=180, compressor_spec_kwh_per_kg=2.1, line_pack_capacity_kg=700),
    link("potenza_napoli_elec", "electric_line", "potenza", "napoli", max_power_mw=25, loss_per_1000km=0.06, bidirectional=True),
    link("napoli_firenze_h2", "h2_pipeline", "napoli", "firenze", diameter_m=0.45, max_flow_kg_h=350, compressor_spec_kwh_per_kg=2.1, line_pack_capacity_kg=1100),
    link("napoli_firenze_elec", "electric_line", "napoli", "firenze", max_power_mw=45, loss_per_1000km=0.06, bidirectional=True),
    link("firenze_bologna_elec", "electric_line", "firenze", "bologna", max_power_mw=35, loss_per_1000km=0.06, bidirectional=True),
    link("firenze_genova_h2", "h2_pipeline", "firenze", "genova", diameter_m=0.4, max_flow_kg_h=300, compressor_spec_kwh_per_kg=2.2, line_pack_capacity_kg=1000),
    link("firenze_genova_elec", "electric_line", "firenze", "genova", max_power_mw=40, loss_per_1000km=0.06, bidirectional=True),
    link("bologna_torino_h2", "h2_pipeline", "bologna", "torino", diameter_m=0.45, max_flow_kg_h=350, compressor_spec_kwh_per_kg=2.2, line_pack_capacity_kg=1200),
    link("bologna_torino_elec", "electric_line", "bologna", "torino", max_power_mw=50, loss_per_1000km=0.06, bidirectional=True),
    link("milano_torino_elec", "electric_line", "milano", "torino", max_power_mw=45, loss_per_1000km=0.06, bidirectional=True),
    link("bologna_venezia_h2", "h2_pipeline", "bologna", "venezia", diameter_m=0.4, max_flow_kg_h=300, compressor_spec_kwh_per_kg=2.2, line_pack_capacity_kg=1000),
    link("bologna_venezia_elec", "electric_line", "bologna", "venezia", max_power_mw=40, loss_per_1000km=0.06, bidirectional=True),
]
cfg["network"]["links"].extend(new_links)

with open(OUT, "w") as f:
    yaml.dump(cfg, f, sort_keys=False, default_flow_style=None, width=120)

print(f"S4 network: {len(cfg['network']['sites'])} sites, {len(cfg['network']['links'])} links -> {OUT}")
