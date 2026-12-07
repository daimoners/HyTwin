"""Ottimo con flussi vincolati (neighbour) su un intervallo di giornate + rigioco. Uso: t3_nb30b.py SEED0 SEED1 POOL OUT"""
import sys, json, time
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
    keep = ("cost", "co2", "unmet", "curt", "dh2", "objective", "el_kwh", "fc_kwh", "dr_kwh")
    return seed, {"lp": {k: r[k] for k in keep}, "sim": replay(env, seed, r["actions"]), "s": round(ts)}

if __name__ == "__main__":
    a, b, pool, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    with Pool(pool) as p:
        res = dict(p.map(one, range(a, b), chunksize=1))
    json.dump(res, open(out, "w")); print("fatto", len(res))
