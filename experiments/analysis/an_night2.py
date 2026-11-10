import json, os, re, glob, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
def c15(r): return r[0] - 1.5 * r[4]
def load(pat):
    out = {}
    for f in glob.glob(f"{D}/{pat}/eval.json"):
        s = int(re.search(r"_s(\d+)$", os.path.basename(os.path.dirname(f))).group(1))
        out[s] = json.load(open(f))
    return out
def metr(ev):  # per ckpt: (30g corr, 30g co2, 30g unmet, 1g corr, 1g co2)
    return {k: (np.mean([c15(r) for r in v["30g"]]), np.mean([r[1] for r in v["30g"]]), np.mean([r[2] for r in v["30g"]]),
                np.mean([c15(r) for r in v["1g"]]), np.mean([r[1] for r in v["1g"]])) for k, v in ev.items() if isinstance(v, dict) and k != "best_model.zip"}
cl = metr(json.load(open(f"{D}/000__classico_large/eval.json")))["classico"]
def group(pat): return {s: metr(e) for s, e in load(pat).items()}
REF = {"A1": group("*__A1_fc_g099_1g_s*"), "A5": group("*__A5_fc_g099_10g_s*"), "A0": group("*__A0_nofc_g099_1g_s*")}
def cmp(name, pat, ck, ref, rck, paired=False):
    g = group(pat)
    a = {s: m[ck + ".zip"] for s, m in g.items() if ck + ".zip" in m}; b = {s: m[rck + ".zip"] for s, m in REF[ref].items() if rck + ".zip" in m}
    if not a: return
    A = np.array(list(a.values())); B = np.array(list(b.values()))
    if paired:
        ss = sorted(set(a) & set(b)); d = np.array([a[s] for s in ss]) - np.array([b[s] for s in ss])
        mu, se = d.mean(0), d.std(0, ddof=1) / np.sqrt(len(d))
    else:
        mu = A.mean(0) - B.mean(0); se = np.sqrt(A.var(0, ddof=1) / len(A) + B.var(0, ddof=1) / len(B))
    t = mu / se
    print(f"{name:22s} {ck[5:]:>8s} n={len(A)} | 30g {A[:,0].mean():7.0f} ({100*mu[0]/B[:,0].mean():+5.1f}% t{t[0]:+4.1f}) vs cl {100*(A[:,0].mean()/cl[0]-1):+5.1f}% | CO2 30g {100*mu[1]/B[:,1].mean():+5.1f}% t{t[1]:+4.1f} | 1g {A[:,3].mean():5.0f} ({100*mu[3]/B[:,3].mean():+5.1f}% t{t[3]:+4.1f}) | rif {ref}@{rck[5:]}")
print(f"classico: 30g {cl[0]:.0f}, CO2 {cl[1]:.0f}, 1g {cl[3]:.0f}")
print("== varianti a 1M (riferimento A1 1M, previsioni, 8 seed)")
for n in ["N1_normobs", "S1_sac", "H1_lr1e-3", "H2_lr1e-4", "H3_rete256", "H4_epoche20", "H5_batch64", "H6_ent002"]:
    for ck in ("ckpt_500000", "ckpt_1000000"):
        cmp(n, f"*__{n}_s*", ck, "A1", ck)
print("== 3M (riferimento A1 stesso checkpoint)")
for n in ["F1_perfette", "R1_soc"]:
    for ck in ("ckpt_1000000", "ckpt_3000000"):
        cmp(n, f"*__{n}_s*", ck, "A1", ck)
print("== due fasi (A1 8M + episodi 10 giorni), confronto appaiato con A1 8M stesso seed, e con A5 3M")
for ck in ("ckpt_500000", "ckpt_1000000", "ckpt_2000000"):
    cmp("T1_duefasi", "*__T1_duefasi_s*", ck, "A1", "ckpt_8000000", paired=True)
cmp("T1_duefasi", "*__T1_duefasi_s*", "ckpt_2000000", "A5", "ckpt_3000000")
print("== tempi di addestramento (min, mediana)")
for n in ["N1_normobs", "S1_sac", "H1_lr1e-3", "H2_lr1e-4", "H3_rete256", "H4_epoche20", "H5_batch64", "H6_ent002", "F1_perfette", "R1_soc", "T1_duefasi"]:
    ts = [json.load(open(f))["train_s"] / 60 for f in glob.glob(f"{D}/*__{n}_s*/train.json")]
    print(f"  {n:14s} {np.median(ts):6.0f} min (n={len(ts)})")
