import json, glob, re, numpy as np
c15 = lambda r: r[0] - 1.5 * r[4]
def m(rows, k): return np.mean([f(r) for r in rows[:k]]) if False else None
def stats(v, n30=5):
    a = v["30g"][:n30]; b = v["1g"]
    return np.array([np.mean([c15(r) for r in a]), np.mean([r[1] for r in a]), np.mean([r[2] for r in a]) / 1e3, np.mean([r[3] for r in a]) / 1e3,
                     np.mean([c15(r) for r in b]), np.mean([r[1] for r in b])])
cl = json.load(open("300__classico_fisico/eval.json"))["classico"]
C5, C15 = stats(cl, 5), stats(cl, 15)
print("classico 5sim : 30g %.0f €  CO2 %.0f kg  unmet %.0f MWh  taglio %.0f MWh | 1g %.0f €  CO2 %.0f" % tuple(C5))
print("classico 15sim: 30g %.0f €  CO2 %.0f kg  unmet %.0f MWh  taglio %.0f MWh" % tuple(C15[:4]))
G = {}
for f in sorted(glob.glob("3*__*/eval.json")):
    n = f.split("/")[0].split("\\")[0]; mm = re.match(r"\d+__(.+)_s(\d+)$", n)
    if not mm or mm.group(1) == "classico_fisico": continue
    G.setdefault(mm.group(1), {})[int(mm.group(2))] = json.load(open(f))
def t(d): return d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
print("\nmedia sui seed (5 sim da 30g); % vs classico; t vs classico")
for g, ss in G.items():
    cks = sorted({k for e in ss.values() for k in e}, key=lambda k: int(re.findall(r"\d+", k)[0]) if re.findall(r"\d+", k) else 0)
    for k in cks:
        if "best" in k: continue
        X = np.array([stats(e[k]) for e in ss.values() if k in e])
        p = 100 * (X.mean(0) / C5 - 1)
        print(f"{g:15s} {k[5:-4]:>8s} n={len(X)} | 30g {X[:,0].mean():6.0f} ({p[0]:+5.1f}% t{t(X[:,0]-C5[0]):+5.1f}) CO2 {p[1]:+5.1f}% unmet {X[:,2].mean():4.1f} taglio {X[:,3].mean():4.0f} | 1g {X[:,4].mean():5.0f} ({p[4]:+5.1f}% t{t(X[:,4]-C5[4]):+5.1f}) CO2 {p[5]:+5.1f}%")
print("\ncheckpoint finali su 15 sim da 30g")
for g, ss in G.items():
    k = max(next(iter(ss.values())), key=lambda k: int(re.findall(r"\d+", k)[0]) if re.findall(r"\d+", k) else -1)
    X = np.array([stats(e[k], 15) for e in ss.values() if len(e[k]["30g"]) >= 15])
    if len(X): print(f"{g:15s} {k[5:-4]:>8s} n={len(X)} | 30g {X[:,0].mean():6.0f} ({100*(X[:,0].mean()/C15[0]-1):+5.1f}% t{t(X[:,0]-C15[0]):+5.1f}) seed {X[:,0].min():.0f}-{X[:,0].max():.0f} CO2 {100*(X[:,1].mean()/C15[1]-1):+5.1f}% unmet {X[:,2].mean():.1f} taglio {X[:,3].mean():.0f}")
def paired(ga, ka, gb, kb, lab):
    ss = sorted(set(G[ga]) & set(G[gb])); d = np.array([stats(G[ga][s][ka]) - stats(G[gb][s][kb]) for s in ss]); B = np.array([stats(G[gb][s][kb]) for s in ss]).mean(0)
    print(f"{lab:32s} n={len(ss)} | 30g {100*d[:,0].mean()/B[0]:+5.1f}% t{t(d[:,0]):+5.1f} CO2 {100*d[:,1].mean()/B[1]:+5.1f}% t{t(d[:,1]):+4.1f} taglio {d[:,3].mean():+4.0f} MWh | 1g {100*d[:,4].mean()/B[4]:+5.1f}% t{t(d[:,4]):+5.1f}")
print("\nconfronti appaiati per seed (5 sim)")
for ck in ("ckpt_1000000.zip", "ckpt_3000000.zip"):
    paired("PX_fc_tubi_3M", ck, "P1_fc_8M", ck, f"PX vs P1 @{ck[5:-4]}")
    paired("P0_noprev_3M", ck, "P1_fc_8M", ck, f"P0 vs P1 @{ck[5:-4]}")
    paired("P5_fc_10g_3M", ck, "P1_fc_8M", ck, f"P5 vs P1 @{ck[5:-4]}")
paired("P1_fc_8M", "ckpt_8000000.zip", "P1_fc_8M", "ckpt_3000000.zip", "P1 8M vs P1 3M")
paired("PT_duefasi", "ckpt_2000000.zip", "P1_fc_8M", "ckpt_8000000.zip", "PT(+2M) vs P1 8M")
print("\ntempi addestramento (ore, mediana)")
for g in G:
    ts = [json.load(open(f))["train_s"] / 3600 for f in glob.glob(f"3*__{g}_s*/train.json")]
    print(f"  {g:15s} {np.median(ts):5.1f} h (n={len(ts)})")
