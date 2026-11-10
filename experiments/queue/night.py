"""Prova lunga Task 3 (29/10 -> 2/11). Un job = addestramento + valutazione dei salvataggi intermedi.

  python night.py train KEY=VAL ...   (gira nella cartella del codice: ~/HyTwin, o ~/HyTwin_orig per code=orig)
  python night.py eval  KEY=VAL ...   (gira sempre in ~/HyTwin, simulatore attuale)

Chiavi: out, net (large|pilot), seed, steps, ckpts (lista di step separati da virgola), gamma, ep_days,
n_envs, n_steps, forecast (none|noisy|perfect), fvars (all|price|renload), history (0|1), code (cur|orig),
classico (1 = solo valutazione del controllore classico), pool (processi per la valutazione).
Notte 2-3/11: algo (ppo|sac), lr, ent, epochs, batch, arch (es. 256,256), normobs (1 = VecNormalize sulle
osservazioni, statistiche salvate accanto ai checkpoint), soc (1 = SOC iniziale casuale per sito), init (modello
da cui continuare), robust=1 + models (lista di zip, separati da virgola) + scen (outage5|fcnoise2|none).
"""
import json, os, sys, time, resource
from collections import deque
import numpy as np

CFG = {"large": "config/italy_network_large.yaml", "pilot": "config/italy_network_pilot.yaml"}
P = dict(net="large", seed="0", steps="300000", ckpts="", gamma="0.99", ep_days="1", n_envs="4", n_steps="576",
         forecast="none", fvars="all", history="0", code="cur", classico="0", pool="4",
         algo="ppo", lr="", ent="", epochs="", batch="", arch="", normobs="0", soc="0", init="",
         robust="0", models="", scen="none", pipeobs="0", n30final="5")


def args():
    p = dict(P)
    p.update(kv.split("=", 1) for kv in sys.argv[2:])
    return p


def env_class(p):
    """Ambiente del simulatore attuale con le varianti del punto 3 (fvars, history) fatte qui, non nel repo."""
    from hytwin.rl.network_environment import NetworkH2GridEnv
    from gymnasium import spaces
    keep = {"all": [0, 1, 2], "price": [2], "renload": [0, 1]}[p["fvars"]]
    hist = p["history"] == "1"
    fc = p["forecast"]
    soc = p["soc"] == "1"
    pipe = p["pipeobs"] == "1"

    class VarEnv(NetworkH2GridEnv):
        def __init__(self, *a, **k):
            k["forecast"] = fc
            super().__init__(*a, **k)
            n = self._n
            extra = (-3 * (3 - len(keep)) * n if fc != "none" else 0) + (6 * n if hist else 0) + (n if pipe else 0)
            if extra:
                d = self.observation_space.shape[0] + extra
                self.observation_space = spaces.Box(-2.0, 2.0, shape=(d,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            self._hist = deque(maxlen=144)
            obs, info = super().reset(seed=seed, options=options)
            if soc:
                for tanks in self._twin._tanks_by_site.values():
                    x = float(self.np_random.uniform(0.0, 1.0))
                    for t in tanks:
                        t._n = t._n_min + x * (t._n_max - t._n_min)
                self._prev_h2_total = self._total_h2()
                obs = self._observe_cold()
            return obs, info

        def _site_forecast_feats(self):
            f = super()._site_forecast_feats()
            if not f or len(keep) == 3:
                return f
            return np.array(f).reshape(self._n, 3, 3)[:, :, keep].reshape(-1).tolist()

        def _hist_feats(self):
            # medie delle ultime 0-6 h e 6-24 h per sito (ren/ref, carico/ref, prezzo/0,5); 0 se non ancora viste
            h = np.array(self._hist) if self._hist else np.zeros((0, self._n, 3))
            out = []
            for a, b in ((0, 36), (36, 144)):
                w = h[max(0, len(h) - b):max(0, len(h) - a)]
                out.append(w.mean(0) if len(w) else np.zeros((self._n, 3)))
            return np.stack(out).transpose(1, 0, 2).reshape(-1).tolist()

        def _pipe_feats(self):
            # H2 già in viaggio nei tubi verso ciascun sito, in frazione della capacità dei suoi serbatoi
            from hytwin.network.dispatch import site_capacity_kg
            tw = self._twin; out = []
            for s in self._site_ids:
                kg = sum(tw._pipe_models[l.id].linepack_kg for l in self._topo.links.values()
                         if l.link_type.value == "h2_pipeline" and l.to_site == s)
                out.append(kg / max(site_capacity_kg(tw._tanks_by_site[s]), 1.0))
            return out

        def _with_pipe(self, o):
            return np.concatenate([o, np.array(self._pipe_feats(), np.float32)]).clip(-2, 2) if pipe else o

        def _observe_cold(self):
            o = super()._observe_cold()
            o = np.concatenate([o, np.array(self._hist_feats(), np.float32)]).clip(-2, 2) if hist else o
            return self._with_pipe(o)

        def _observe(self, ns):
            o = super()._observe(ns)
            if hist:
                self._hist.append([[ns.nodes[s].renewable_kw / self._renew_ref[s], ns.nodes[s].load_kw / self._load_ref[s],
                                    ns.nodes[s].price_eur_kwh / 0.5] for s in self._site_ids])
                o = np.concatenate([o, np.array(self._hist_feats(), np.float32)]).clip(-2, 2)
            return self._with_pipe(o)

    return VarEnv


def train(p):
    import stable_baselines3
    from stable_baselines3.common.callbacks import BaseCallback
    import hytwin.rl.network_trainer as nt
    from hytwin.simulation.scenario import Scenario
    out = p["out"]; os.makedirs(out, exist_ok=True)
    g = float(p["gamma"])
    over = {"gamma": g}
    for key, name, f in (("lr", "learning_rate", float), ("ent", "ent_coef", float), ("epochs", "n_epochs", int),
                         ("batch", "batch_size", int)):
        if p[key]:
            over[name] = f(p[key])
    if p["arch"]:
        over["policy_kwargs"] = {"net_arch": [int(x) for x in p["arch"].split(",")]}
    base = stable_baselines3.PPO
    init = p["init"]
    import subprocess
    while init and not os.path.exists(init):     # modello di partenza ancora in addestramento (stessa coda)
        if os.environ.get("RUOLO", "principale") != "principale":   # sulla secondaria: può essere stato addestrato sulla principale
            d = os.path.dirname(init); os.makedirs(d, exist_ok=True)
            subprocess.run(["rsync", "-a", f"principale:t3_night/results/{os.path.basename(d)}/{os.path.basename(init)}", d + "/"],
                           stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        if not os.path.exists(init):
            time.sleep(60)
    if init:
        time.sleep(30)                            # il salvataggio potrebbe essere appena iniziato

    class PPO(base):
        def __init__(self, *a, **k):
            k.update(over)
            super().__init__(*a, **k)
            if init and hasattr(self, "policy"):   # continua da un modello esistente (stessa osservazione)
                self.policy.load_state_dict(base.load(init, device="cpu").policy.state_dict())

    def sac(policy, env, **k):
        from stable_baselines3 import SAC
        return SAC(policy, env, learning_rate=over.get("learning_rate", 3e-4), gamma=g, batch_size=256,
                   buffer_size=300_000, learning_starts=10_000, seed=k.get("seed"), device=k.get("device", "cpu"),
                   policy_kwargs=over.get("policy_kwargs"), verbose=0)
    stable_baselines3.PPO = sac if p["algo"] == "sac" else PPO
    kw = {}
    if p["normobs"] == "1":
        from stable_baselines3.common import vec_env

        class VN(vec_env.VecNormalize):
            def __init__(self, venv, **k):
                super().__init__(venv, norm_obs=True, norm_reward=False, gamma=g)
        vec_env.VecNormalize = VN
        kw["normalize_reward"] = True        # accende il wrapper (qui sulle sole osservazioni)
    if p["code"] == "cur":
        nt.NetworkH2GridEnv = env_class(p)        # make_env usa il nome del modulo
    ckpts = sorted(int(float(x)) for x in p["ckpts"].split(",") if x)

    class Milestones(BaseCallback):
        def __init__(self):
            super().__init__(); self.todo = list(ckpts)

        def _on_step(self):
            while self.todo and self.num_timesteps >= self.todo[0]:
                c = self.todo.pop(0)
                self.model.save(f"{out}/ckpt_{c}")
                vn = self.model.get_vec_normalize_env()
                if vn is not None and vn.norm_obs:
                    np.savez(f"{out}/obsrms_{c}.npz", mean=vn.obs_rms.mean, var=vn.obs_rms.var)
            return True

    topo = Scenario.from_yaml(CFG[p["net"]]).topology()
    t0 = time.time()
    model = nt.train_network_agent(topo, timesteps=int(float(p["steps"])), n_envs=int(p["n_envs"]),
                                   n_steps=int(p["n_steps"]), seed=int(p["seed"]), episode_steps=144 * int(p["ep_days"]),
                                   save_path=f"{out}/model", callback=Milestones(), device="cpu", **kw)
    import hytwin
    info = {"code": os.path.dirname(os.path.dirname(hytwin.__file__)), "train_s": round(time.time() - t0), "gamma": model.gamma, "steps": int(model.num_timesteps),
            "maxrss_mb_children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024,
            "maxrss_mb_self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}
    json.dump(info, open(f"{out}/train.json", "w"))
    print(info)


def episodes(env, model, seeds, steps, legacy, rms=None, scen="none"):
    from hytwin.control.network_controller import NetworkClassicalController as C
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed); h0 = env._total_h2(); ctrl = C.from_network(env._twin, soc_target=0.5); prev = None; decode = env._decode
        if scen == "outage5":
            for ms in env._twin._grid_conn_by_site.values():
                for m in ms:
                    m._outage_rate *= 5
        month = env._ts.month
        tot = np.zeros(4)
        for _ in range(steps):
            if model is None:
                dec = ctrl.compute_actions(prev, env._ts); env._decode = lambda _x, d=dec: d; a = np.zeros(env.action_space.shape, np.float32)
            else:
                o = obs if rms is None else np.clip((obs - rms["mean"]) / np.sqrt(rms["var"] + 1e-8), -10, 10)
                a = model.predict(o, deterministic=True)[0]
                if legacy:
                    a = a[env._legacy_idx]
            obs, _, _, _, info = env.step(a); env._decode = decode
            ns = prev = info["network_state"]
            tot += (ns.total_cost_eur_step + env._dr_shed_kw() / 6 * 0.2, ns.total_co2_kg_step, ns.unmet_demand_kw / 6, ns.total_curtailed_kw / 6)
        rows.append(list(tot) + [env._total_h2() - h0, month])
    return rows


def eval_one(job):
    p, path = job
    from stable_baselines3 import PPO, SAC
    if p["scen"] == "fcnoise2":
        import hytwin.rl.network_environment as ne
        ne.FORECAST_ERR = ne.FORECAST_ERR * 2
    from hytwin.simulation.scenario import Scenario
    topo = Scenario.from_yaml(CFG[p["net"]]).topology()
    E = env_class(p)
    model = ((SAC if p["algo"] == "sac" else PPO).load(path, device="cpu")) if path else None
    rf = path and path.replace("ckpt_", "obsrms_").replace(".zip", ".npz")
    rms = dict(np.load(rf)) if rf and os.path.exists(rf) else None
    legacy = model is not None and model.action_space.shape[0] != E(topo).action_space.shape[0]
    t0 = time.time()
    sc = p["scen"]
    final = path is None or path.endswith(f"ckpt_{int(float(p['steps']))}.zip")
    n30 = int(p["n30final"]) if final else 5           # le prime 5 sono sempre le stesse (4000-4004)
    r = {"30g": episodes(E(topo, episode_steps=30 * 144), model, range(4000, 4000 + n30), 30 * 144, legacy, rms, sc),
         "1g": episodes(E(topo), model, range(2000, 2030), 144, legacy, rms, sc)}
    r["eval_s"] = round(time.time() - t0)
    return path, r


def evaluate(p):
    from multiprocessing import Pool
    out = p["out"]; os.makedirs(out, exist_ok=True)
    if p["robust"] == "1":
        todo = [(p, m if m != "classico" else None) for m in p["models"].split(",")]
    elif p["classico"] == "1":
        todo = [(p, None)]
    else:
        todo = [(p, f"{out}/{f}") for f in sorted(os.listdir(out)) if f.startswith("ckpt_")]
    with Pool(min(int(p["pool"]), len(todo))) as pool:
        res = dict(pool.map(eval_one, todo))
    res = {("/".join(k.split("/")[-2:]) if p["robust"] == "1" else os.path.basename(k)) if k else "classico": v for k, v in res.items()}
    json.dump(res, open(f"{out}/eval.json", "w"))
    print({k: round(float(np.mean([r[0] for r in v["30g"]]))) for k, v in res.items()})


if __name__ == "__main__":
    {"train": train, "eval": evaluate}[sys.argv[1]](args())
