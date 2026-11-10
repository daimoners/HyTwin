"""Risultati per stagione (giornate singole 2000-2029; mese dalle valutazioni della notte 2, stessi seed)."""
import json, glob, os, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
c15 = lambda r: r[0] - 1.5 * r[4]
ev = json.load(open(glob.glob(f"{D}/*__RB_classico_guasti5/eval.json")[0]))["classico"]
month1 = [int(r[5]) for r in ev["1g"]]; month30 = [int(r[5]) for r in ev["30g"]]
print("mesi giornate:", month1); print("mese di inizio delle 5 simulazioni da 30 giorni:", month30)
S = {12: "inverno", 1: "inverno", 2: "inverno", 3: "primavera", 4: "primavera", 5: "primavera", 6: "estate", 7: "estate", 8: "estate", 9: "autunno", 10: "autunno", 11: "autunno"}
cl = [c15(r) for r in json.load(open(f"{D}/000__classico_large/eval.json"))["classico"]["1g"]]
def grp(pat, ck):
    rows = []
    for f in glob.glob(f"{D}/{pat}/eval.json"):
        e = json.load(open(f))
        if ck in e: rows.append([c15(r) for r in e[ck]["1g"]])
    return np.mean(rows, 0), len(rows)
for name, pat, ck in (("RL previsioni 8M", "*__A1_fc_g099_1g_s*", "ckpt_8000000.zip"), ("RL due fasi +0,5M", "*__T1_duefasi_s*", "ckpt_500000.zip"),
                      ("RL senza previsioni 3M", "*__A0_nofc_g099_1g_s*", "ckpt_3000000.zip"), ("RL 10 giorni 3M", "*__A5_fc_g099_10g_s*", "ckpt_3000000.zip")):
    rl, n = grp(pat, ck)
    print(f"== {name} (n={n} seed)")
    for s in ("inverno", "primavera", "estate", "autunno"):
        idx = [i for i, m in enumerate(month1) if S[m] == s]
        a, b = np.mean([cl[i] for i in idx]), np.mean([rl[i] for i in idx])
        print(f"  {s:9s} giornate {len(idx):2d} | classico {a:6.0f} €/g | RL {b:6.0f} €/g | {100*(b/a-1):+5.1f}%")
