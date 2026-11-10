import json, numpy as np
r = json.load(open("output/t3_scala/eval_30giorni.json"))
cfg = {c: np.mean([[d[k] for d in r[f"{c}_s{s}"]] for s in (0, 1)], axis=0) for c in ("A_base", "B_norm", "C_rit") for k in ["eco"]}
cfgR = {c: np.mean([[d["R_base"] for d in r[f"{c}_s{s}"]] for s in (0, 1)], axis=0) for c in ("A_base", "B_norm", "C_rit")}
cl = np.array([d["eco"] for d in r["classico"]])
se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
for a, b in [("B_norm", "A_base"), ("C_rit", "A_base"), ("C_rit", "B_norm")]:
    d = cfg[a] - cfg[b]; dr = cfgR[a] - cfgR[b]
    print(f"{a} - {b}: eco {d.mean():+.1f} ± {se(d):.1f} €/giorno | R_base {dr.mean():+.1f} ± {se(dr):.1f}")
for c in cfg:
    d = cfg[c] - cl; print(f"{c} (media 2 seed) - classico: eco {d.mean():+.1f} ± {se(d):.1f} ({100*d.mean()/cl.mean():+.1f}%) | giorni migliori del classico {np.sum(d<0)}/30")
