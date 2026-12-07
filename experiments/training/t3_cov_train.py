"""Prova copertura degli stati (rete grande). Uso: python t3_cov_train.py {soc|ep10|ep10g} SEED OUTDIR
soc  = episodi da 1 giorno, SOC iniziale casuale 0-1 per sito; ep10 = episodi da 10 giorni; ep10g = 10 giorni + gamma 0.998.
Scelta del best model disattivata (si valuta il modello finale)."""
import sys, time
import stable_baselines3
from stable_baselines3.common import vec_env
import hytwin.rl.network_trainer as nt
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.simulation.scenario import Scenario


class RandomSocEnv(NetworkH2GridEnv):
    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        for tanks in self._twin._tanks_by_site.values():
            soc = float(self.np_random.uniform(0.0, 1.0))
            for t in tanks:
                t._n = t._n_min + soc * (t._n_max - t._n_min)
        self._prev_h2_total = self._total_h2()
        return self._observe_cold(), info


def with_gamma(cls, gamma):
    class Patched(cls):
        def __init__(self, *a, **k):
            k["gamma"] = gamma
            super().__init__(*a, **k)
    Patched.__name__ = cls.__name__
    return Patched


if __name__ == "__main__":
    cfg, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if cfg == "soc":
        nt.NetworkH2GridEnv = RandomSocEnv
    if cfg == "ep10g":     # train_network_agent importa PPO e VecNormalize dentro la funzione
        stable_baselines3.PPO = with_gamma(stable_baselines3.PPO, 0.998)
        vec_env.VecNormalize = with_gamma(vec_env.VecNormalize, 0.998)
    topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
    t0 = time.time()
    model = nt.train_network_agent(topo, timesteps=300_000, n_envs=4, n_steps=576, seed=seed,
                                   episode_steps=10 * 144 if cfg.startswith("ep10") else 144,
                                   save_path=f"{out}/model", verbose=1, eval_every=10**12)
    print("gamma usato:", model.gamma, "| durata_train_s", round(time.time() - t0))
