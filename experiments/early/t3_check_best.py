"""Verifica fix 'best model': best_model.zip (miglior media di 10 episodi di training) vs modello finale, 30 giornate."""
import glob, os, re, sys
import numpy as np
from stable_baselines3 import PPO
OUTB = sys.argv[1] if len(sys.argv) > 1 else "output/t3_scala"
sys.argv = [sys.argv[0], "/tmp/none"]          # t3_eval_scala: non carica modelli da OUT
exec(open(os.path.expanduser("~/t3_script/t3_eval_scala.py")).read().split("POL = ")[0])   # riusa run()

se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
for d in sorted(glob.glob(f"{OUTB}/*/")):
    fin, best = d + "model.zip", d + "best_model.zip"
    log = open(d + "train_log.txt").read()
    t_start = os.path.getmtime(d + "train_log.txt") - int(re.search(r"durata_s (\d+)", log)[1])
    frac = (os.path.getmtime(best) - t_start) / (os.path.getmtime(fin) - t_start)
    res = {}
    for name, path in (("finale", fin), ("best", best)):
        m = PPO.load(path, device="cpu")
        res[name] = run(lambda o, p, c, m=m: to01(m, m.predict(o, deterministic=True)[0]))
    eco = {k: np.array([x["eco"] for x in v]) for k, v in res.items()}
    R = {k: np.array([x["R_base"] for x in v]) for k, v in res.items()}
    de, dr = eco["best"] - eco["finale"], R["best"] - R["finale"]
    print(f"{d.split('/')[-2]:10s} best salvato a ~{frac:4.0%} dell'addestramento | eco finale {eco['finale'].mean():7.1f} best {eco['best'].mean():7.1f} "
          f"(best-finale {de.mean():+6.1f} ± {se(de):4.1f}) | R_base best-finale {dr.mean():+6.1f} ± {se(dr):4.1f}")
