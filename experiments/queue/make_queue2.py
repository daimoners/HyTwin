"""Coda notte 2->3/11 (punti 4,5,7,8,9,10,11). Prima i lavori corti; seed 4-5 in fondo come riempitivo."""
import os, sys, glob
D = sys.argv[1]; R = sys.argv[2]; os.makedirs(D, exist_ok=True)
M = 1_000_000
def ck(*xs): return "ckpts=" + ",".join(str(int(x * M)) for x in xs)
one = f"forecast=noisy steps={M} " + ck(.5, 1)
three = f"steps={3*M} " + ck(.5, 1, 2, 3)
V = {"N1_normobs": f"normobs=1 {one}", "S1_sac": f"algo=sac {one}",
     "H1_lr1e-3": f"lr=1e-3 {one}", "H2_lr1e-4": f"lr=1e-4 {one}", "H3_rete256": f"arch=256,256 {one}",
     "H4_epoche20": f"epochs=20 {one}", "H5_batch64": f"batch=64 {one}", "H6_ent002": f"ent=0.02 {one}",
     "F1_perfette": f"forecast=perfect {three}", "R1_soc": f"forecast=noisy soc=1 {three}"}
# modello da 8M (stesso seed) copiato in ~/t3_modelli su entrambe le macchine; percorso relativo a ~/HyTwin
T = lambda s: f"forecast=noisy ep_days=10 init=../t3_modelli/1_migliore_costo_previsioni_8M/seed{s}.zip steps={2*M} " + ck(.5, 1, 2)
m = lambda d: ",".join(f"../t3_modelli/{d}/seed{s}.zip" for s in range(4))
jobs = [("RB_classico_guasti5", "robust=1 models=classico scen=outage5"),
        ("RB_costo_guasti5", f"robust=1 forecast=noisy scen=outage5 models={m('1_migliore_costo_previsioni_8M')}"),
        ("RB_costo_prev2", f"robust=1 forecast=noisy scen=fcnoise2 models={m('1_migliore_costo_previsioni_8M')}"),
        ("RB_co2_guasti5", f"robust=1 forecast=noisy ep_days=1 scen=outage5 models={m('2_migliore_30giorni_co2_episodi10g_3M')}"),
        ("RB_co2_prev2", f"robust=1 forecast=noisy scen=fcnoise2 models={m('2_migliore_30giorni_co2_episodi10g_3M')}"),
        ("RB_noprev_guasti5", f"robust=1 forecast=none scen=outage5 models={m('3_senza_previsioni_3M')}")]
for seeds in ((0, 1, 2, 3), (4, 5)):
    jobs += [(f"{n}_s{s}", f"{a} seed={s}") for s in seeds for n, a in V.items()]
    jobs += [(f"T1_duefasi_s{s}", f"{T(s)} seed={s}") for s in seeds]
for i, (n, a) in enumerate(jobs):
    open(f"{D}/{200 + i:03d}__{n}", "w").write(a + "\n")
tot = sum(int(a.split("steps=")[1].split()[0]) for _, a in jobs if "steps=" in a)
print(len(jobs), "job,", tot / M, "milioni di step")
