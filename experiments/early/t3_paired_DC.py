import json, numpy as np
se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
for tag, f in (("300k", "output/t3_azioni/eval_30giorni_CvsD.json"), ("600k", "output/t3_azioni/eval_30giorni_600k.json")):
    r = json.load(open(f)); cl = np.array([d["eco"] for d in r["classico"]])
    m = {c: {k: np.mean([[d[k] for d in r[f"{c}_s{s}"]] for s in (0, 1)], axis=0) for k in ("eco", "R_base", "co2", "fc", "dh2")} for c in ("C_rit", "D")}
    de, dr = m["D"]["eco"] - m["C_rit"]["eco"], m["D"]["R_base"] - m["C_rit"]["R_base"]
    print(f"{tag}: D-C eco {de.mean():+.1f} ± {se(de):.1f} €/giorno (D peggio in {np.sum(de>0)}/30 giorni) | R {dr.mean():+.1f} ± {se(dr):.1f} | "
          f"eco C {m['C_rit']['eco'].mean():.0f} D {m['D']['eco'].mean():.0f} | vs classico C {100*(m['C_rit']['eco'].mean()/cl.mean()-1):+.1f}% D {100*(m['D']['eco'].mean()/cl.mean()-1):+.1f}%")
