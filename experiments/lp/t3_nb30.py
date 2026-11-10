"""Ottimo con flussi vincolati (neighbour) sulle 30 giornate di valutazione 2000-2029 + rigioco nel simulatore."""
import os, json, time, numpy as np
from multiprocessing import Pool

def one(seed):
    import hytwin.rl.network_environment as ne
    from hytwin.simulation.scenario import Scenario
    from hytwin.network.lp_benchmark import solve_episode, replay
    topo = Scenario.from_yaml("config/italy_network_large.yaml").topology()
    env = ne.NetworkH2GridEnv(topo); env.reset(seed=seed)
    t0 = time.time(); r = solve_episode(env, 144, lines_mode="neighbour"); ts = time.time() - t0
    if r["status"]:
        return seed, {"status": r["status"]}
    rp = replay(env, seed, r["actions"])
    keep = ("cost", "co2", "unmet", "curt", "dh2", "objective", "el_kwh", "fc_kwh", "dr_kwh")
    return seed, {"lp": {k: r[k] for k in keep}, "sim": rp, "s": round(ts)}

if __name__ == "__main__":
    with Pool(15) as p:
        res = dict(p.map(one, range(2000, 2030), chunksize=1))
    json.dump(res, open(os.path.expanduser("~/t3_script/nb30.json"), "w"))
    print("fatto", sum(1 for v in res.values() if "lp" in v), "giornate")
