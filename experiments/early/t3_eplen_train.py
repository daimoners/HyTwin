"""Prova durata episodi. Uso: python t3_eplen_train.py {base|A_7giorni|B_soc} SEED OUTDIR
base = episodi da 1 giorno (attuale); A = episodi da 7 giorni; B = 1 giorno con SOC iniziale casuale 0.1-0.9 per sito."""
import sys
import hytwin.rl.network_trainer as nt
from hytwin.rl.network_environment import NetworkH2GridEnv
from hytwin.simulation.scenario import Scenario


class RandomSocEnv(NetworkH2GridEnv):
    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        for tanks in self._twin._tanks_by_site.values():
            soc = float(self.np_random.uniform(0.1, 0.9))
            for t in tanks:
                t._n = t._n_min + soc * (t._n_max - t._n_min)
        self._prev_h2_total = self._total_h2()
        return self._observe_cold(), info


if __name__ == "__main__":
    cfg, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if cfg == "B_soc":
        nt.NetworkH2GridEnv = RandomSocEnv          # make_env usa questo nome
    topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
    nt.train_network_agent(topo, timesteps=300_000, n_envs=4, n_steps=576, seed=seed,
                           episode_steps=7 * 144 if cfg == "A_7giorni" else 144,
                           save_path=f"{out}/model", verbose=1)
