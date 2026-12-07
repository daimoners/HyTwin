"""Gioca la stessa giornata con lo stesso agente RL, ma con la previsione di rinnovabili azzerata a ogni passo.

Uso (dalla cartella HyTwin, con la sua .venv):
    .venv/Scripts/python ../Documents/HyTwin_report_CNR/video/log_senza_previsione.py --seed 2023
Scrive out/seed<N>_noren.json con lo stesso formato di "rl" in out/seed<N>.json.
"""
import argparse, json, os, sys
from stable_baselines3 import PPO
from hytwin.simulation.scenario import Scenario
from hytwin.rl import network_environment as ne

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUI)
import log_episodio as L


class SenzaPrevisione:
    """Avvolge il modello: prima di decidere azzera le feature 'rinnovabili previste'."""

    def __init__(self, model, idx):
        self.model, self.idx, self.policy = model, idx, model.policy

    def predict(self, obs, deterministic=True):
        o = obs.copy()
        o[self.idx] = 0.0
        return self.model.predict(o, deterministic=deterministic)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--model", default=os.path.join(QUI, "modelli", "migliore_seed1.zip"))
    a = p.parse_args()
    topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
    env = ne.NetworkH2GridEnv(topo, episode_steps=144, forecast="noisy")
    model = SenzaPrevisione(PPO.load(a.model, device="cpu"), L.ren_forecast_idx(env))
    res = L.run(env, model, a.seed, 144)
    with open(os.path.join(QUI, "out", f"seed{a.seed}_noren.json"), "w") as f:
        json.dump(res, f)
    print(a.seed, res["start"][:10], "RL senza previsione rinnovabili", res["cost_eur_h2adj"])


if __name__ == "__main__":
    main()
