"""Coda riaddestramento 3/11 con temperatura (778c0d4) e bilancio fisico (f72d4ad); elettrolizzatore invariato.
Checkpoint finale e classico valutati su 15 simulazioni da 30 giorni (le prime 5 come sempre).
Le due fasi partono dal nuovo modello da 8M dello stesso seed (attendono che esista). Seed 4-5 in fondo."""
import os, sys
D = sys.argv[1]; os.makedirs(D, exist_ok=True)
M = 1_000_000
def ck(*xs): return "ckpts=" + ",".join(str(int(x * M)) for x in xs)
F = " n30final=15"
V = {"P1_fc_8M": f"forecast=noisy steps={8*M} " + ck(.5, 1, 2, 3, 4, 6, 8) + F,
     "P0_noprev_3M": f"forecast=none steps={3*M} " + ck(.5, 1, 2, 3) + F,
     "P5_fc_10g_3M": f"forecast=noisy ep_days=10 steps={3*M} " + ck(.5, 1, 2, 3) + F,
     "PX_fc_tubi_3M": f"forecast=noisy pipeobs=1 steps={3*M} " + ck(.5, 1, 2, 3) + F}
jobs = [("classico_fisico", "classico=1 net=large" + F)]
jobs += [(f"{n}_s{s}", f"{a} seed={s}") for s in (0, 1, 2, 3) for n, a in V.items()]
jobs += [(f"PT_duefasi_s{s}", None) for s in (0, 1, 2, 3)]
jobs += [(f"{n}_s{s}", f"{a} seed={s}") for s in (4, 5) for n, a in V.items() if n != "PX_fc_tubi_3M"]
jobs += [(f"PT_duefasi_s{s}", None) for s in (4, 5)]
names = [f"{300 + i:03d}__{n}" for i, (n, _) in enumerate(jobs)]
p1 = {n.rsplit("_s", 1)[1]: n for n in names if "__P1_fc_8M_" in n}
tot = 0
for nm, (n, a) in zip(names, jobs):
    if a is None:
        s = n.rsplit("_s", 1)[1]
        a = (f"forecast=noisy ep_days=10 init=../t3_night/results/{p1[s]}/ckpt_8000000.zip steps={2*M} "
             + ck(.5, 1, 2) + F + f" seed={s}")
    open(f"{D}/{nm}", "w").write(a + "\n")
    tot += int(a.split("steps=")[1].split()[0]) if "steps=" in a else 0
print(len(names), "job,", tot / M, "milioni di step"); print("\n".join(names))
