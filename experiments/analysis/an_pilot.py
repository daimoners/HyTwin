import json, glob, re, numpy as np
c15 = lambda r: r[0] - 1.5 * r[4]
def st(v, n=5):
    a = v["30g"][:n]; b = v["1g"]
    return np.array([np.mean([c15(r) for r in a]), np.mean([r[1] for r in a]), np.mean([r[2] for r in a]) / 1e3, np.mean([r[3] for r in a]) / 1e3, np.mean([c15(r) for r in b]), np.mean([r[1] for r in b])])
t = lambda d: d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
def cl(p): return json.load(open(glob.glob(p)[0]))["classico"]
CN, CN15, CO = st(cl("400__*/eval.json")), st(cl("400__*/eval.json"), 15), st(cl("0*__classico_pilot*/eval.json"))
for lab, c in [("classico prima", CO), ("classico dopo", CN), ("classico dopo 15sim", CN15)]:
    print(f"{lab:20s} 30g {c[0]:6.0f} CO2 {c[1]/1e3:4.0f}t unmet {c[2]:4.1f} taglio {c[3]:4.0f} | 1g {c[4]:5.0f} CO2 {c[5]:5.0f}")
def grp(p):
    G = {}
    for f in glob.glob(p + "/eval.json"): G[int(re.search(r"_s(\d+)", f).group(1))] = json.load(open(f))
    return G
def row(lab, G, k, C, n=5):
    X = np.array([st(e[k], n) for e in G.values() if k in e and len(e[k]["30g"]) >= n])
    p = 100 * (X.mean(0) / C - 1)
    print(f"{lab:26s} n={len(X)} | 30g {X[:,0].mean():6.0f} ({p[0]:+5.1f}% t{t(X[:,0]-C[0]):+5.1f}) CO2 {p[1]:+5.1f}% unmet {X[:,2].mean():4.1f} taglio {X[:,3].mean():4.0f} | 1g {X[:,4].mean():5.0f} ({p[4]:+5.1f}% t{t(X[:,4]-C[4]):+5.1f}) CO2 {p[5]:+5.1f}%")
    return X
old = {"E1": grp("0*__E1_pilota_nofc_s*"), "E2": grp("0*__E2_pilota_fc_s*")}; new = {"E1": grp("4*__E1_pilota_nofc_3M_s*"), "E2": grp("4*__E2_pilota_fc_3M_s*")}
print("\nprima delle correzioni (vs classico prima)")
for g in old:
    for k in ("ckpt_300000.zip", "ckpt_1000000.zip"): row(f"{g} {k[5:-4]}", old[g], k, CO)
print("\ndopo (vs classico dopo, 5 sim)")
for g in new:
    for k in ("ckpt_300000.zip", "ckpt_500000.zip", "ckpt_1000000.zip", "ckpt_2000000.zip", "ckpt_3000000.zip"): row(f"{g} {k[5:-4]}", new[g], k, CN)
print("\nfinali 15 sim")
for g in new: row(f"{g} 3M 15sim", new[g], "ckpt_3000000.zip", CN15, 15)
print("\nprevisioni vs senza, stesso seed (5 sim)")
for k in ("ckpt_1000000.zip", "ckpt_3000000.zip"):
    ss = sorted(set(new["E1"]) & set(new["E2"])); d = np.array([st(new["E2"][s][k]) - st(new["E1"][s][k]) for s in ss]); B = np.array([st(new["E1"][s][k]) for s in ss]).mean(0)
    print(f"  {k[5:-4]} 30g {100*d[:,0].mean()/B[0]:+5.1f}% t{t(d[:,0]):+5.1f} CO2 {100*d[:,1].mean()/B[1]:+5.1f}% t{t(d[:,1]):+5.1f} | 1g {100*d[:,4].mean()/B[4]:+5.1f}% t{t(d[:,4]):+5.1f}")
for g in new:
    ts = [json.load(open(f))["train_s"] / 60 for f in glob.glob(f"4*__{g}_pilota*/train.json")]; print(g, "addestramento mediana", round(np.median(ts)), "min")
