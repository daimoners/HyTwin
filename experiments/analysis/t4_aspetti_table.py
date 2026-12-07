import json, numpy as np, sys
d = json.load(open("t4_aspetti.json"))
def val(t, k):
    if k == "ren_used": return t["ren"] - t["curt"]
    if k == "self": return 1 - t["imp"] / t["load"]
    if k == "exp_eur": return t["imp_eur"] - t["net_eur"]
    if k == "dr_eur": return t["dr"] * 0.2
    if k == "h2_eur": return -1.5 * t["dh2"]
    if k == "fc_starts_d": return t["fc_starts"]
    if k == "soc_low_any": return sum(t["soc_low_frac"].values()) / len(t["soc_low_frac"])
    if ":" in k:
        kk, s = k.rsplit(":", 1); return t[kk][s]
    if k == "soc_low_any": return np.mean(list(t["soc_low_frac"].values()))
    return t[k]
def per(ctrl, h, k):  # media sulle sim per controller
    return np.mean([val(t, k) for t in d[ctrl][h].values()])
K = ["ren","ren_used","curt","el","fc","load","dr","unmet","imp","exp","line","self","co2",
     "h2_prod","h2_cons","h2_pipe","dh2","fc_starts_d","soc_mean:milano","soc_end:milano","soc_low_frac:milano","soc_low_any",
     "imp_eur","exp_eur","net_eur","dr_eur","h2_eur","cost_corr"]
rl = [c for c in d if c.startswith("rl")]
for h in ["30g","1g"]:
    print("==", h, "n sim", len(d["classico"][h]))
    for k in K:
        n, c = per("none",h,k), per("classico",h,k)
        r = [per(x,h,k) for x in rl]
        print(f"{k:22s} none {n:12.1f} clas {c:12.1f} rl {np.mean(r):12.1f} [{min(r):.1f}..{max(r):.1f}]  rl/clas {100*(np.mean(r)/c-1) if c else 0:+.1f}%")
print(list(d["classico"]["30g"]["4000"]["soc_mean"]))
