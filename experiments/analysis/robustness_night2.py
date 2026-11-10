import json, glob, os, re, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
c15 = lambda r: r[0] - 1.5 * r[4]
def m(rows): return np.array([np.mean([c15(r) for r in rows]), np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows])])
J = lambda p: json.load(open(glob.glob(f"{D}/{p}/eval.json")[0]))
cl = J("000__classico_large")["classico"]; clo = J("*__RB_classico_guasti5")["classico"]
base = {"1": ("A1_fc_g099_1g", "ckpt_8000000.zip"), "2": ("A5_fc_g099_10g", "ckpt_3000000.zip"), "3": ("A0_nofc_g099_1g", "ckpt_3000000.zip")}
def normal(cfg, s): g, c = base[cfg]; return J(f"*__{g}_s{s}")[c]
for lab, sc in (("30g", "30g"), ("1g", "1g")):
    print(f"== {lab}: costo+H2 | CO2 | unmet kWh  (media 4 seed; tra parentesi variazione rispetto allo scenario normale)")
    n, o = m(cl[sc]), m(clo[sc]); print(f"classico          normale {n[0]:7.0f} {n[1]:7.0f} {n[2]:6.0f} | guasti x5 {o[0]:7.0f} ({100*(o[0]/n[0]-1):+5.1f}%) unmet {o[2]:6.0f} ({100*(o[2]/n[2]-1):+4.0f}%)")
    for job, cfg, nm in (("RB_costo_guasti5", "1", "costo 8M  guasti"), ("RB_costo_prev2", "1", "costo 8M  prev x2"), ("RB_co2_guasti5", "2", "co2 10g   guasti"),
                         ("RB_co2_prev2", "2", "co2 10g   prev x2"), ("RB_noprev_guasti5", "3", "noprev 3M guasti")):
        e = J(f"*__{job}"); N, S = [], []
        for k, v in e.items():
            s = int(re.search(r"seed(\d+)", k).group(1)); S.append(m(v[sc])); N.append(m(normal(cfg, s)[sc]))
        N, S = np.mean(N, 0), np.mean(S, 0); ref = o if "guasti" in nm else n
        print(f"{nm:17s} normale {N[0]:7.0f} {N[1]:7.0f} {N[2]:6.0f} | scenario {S[0]:7.0f} ({100*(S[0]/N[0]-1):+5.1f}%) unmet {S[2]:6.0f} ({100*(S[2]/N[2]-1):+4.0f}%) | vs classico stesso scenario {100*(S[0]/ref[0]-1):+5.1f}% (normale {100*(N[0]/n[0]-1):+5.1f}%)")
