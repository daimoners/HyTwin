"""Genera i job della prova lunga (un file per job, nome = priorità__nome, contenuto = argomenti)."""
import os, sys
D = sys.argv[1]; os.makedirs(D, exist_ok=True)
M = 1_000_000
def ck(*xs): return "ckpts=" + ",".join(str(int(x * M)) for x in xs)
A = {  # nome: argomenti (rete grande, 4 ambienti, n_steps 576)
    "A1_fc_g099_1g":  f"forecast=noisy gamma=0.99 ep_days=1 steps={8*M} " + ck(.5, 1, 2, 3, 4, 6, 8),
    "A0_nofc_g099_1g": f"forecast=none gamma=0.99 ep_days=1 steps={3*M} " + ck(.5, 1, 2, 3),
    "A3_fc_g0998_1g": f"forecast=noisy gamma=0.998 ep_days=1 steps={3*M} " + ck(.5, 1, 2, 3),
    "A5_fc_g099_10g": f"forecast=noisy gamma=0.99 ep_days=10 steps={3*M} " + ck(.5, 1, 2, 3),
    "A7_fc_g0998_10g": f"forecast=noisy gamma=0.998 ep_days=10 steps={3*M} " + ck(.5, 1, 2, 3),
    "A2_fc_g0995_1g": f"forecast=noisy gamma=0.995 ep_days=1 steps={3*M} " + ck(.5, 1, 2, 3),
    "A4_fc_g0999_1g": f"forecast=noisy gamma=0.999 ep_days=1 steps={3*M} " + ck(.5, 1, 2, 3),
    "A6_fc_g0995_10g": f"forecast=noisy gamma=0.995 ep_days=10 steps={3*M} " + ck(.5, 1, 2, 3),
    "A8_fc_g0999_10g": f"forecast=noisy gamma=0.999 ep_days=10 steps={3*M} " + ck(.5, 1, 2, 3),
}
B = {
    "B1_fc_prezzo": "forecast=noisy fvars=price", "B2_fc_rincarico": "forecast=noisy fvars=renload",
    "B3_storico": "forecast=none history=1", "B4_storico_fc": "forecast=noisy history=1",
    "C1_originale": "code=orig forecast=none", "D1_fc_8amb": "forecast=noisy n_envs=8 n_steps=288",
    "E1_pilota_nofc": "net=pilot forecast=none", "E2_pilota_fc": "net=pilot forecast=noisy",
}
B = {k: v + f" steps={M} " + ck(.3, 1) for k, v in B.items()}
jobs = [("classico_large", "classico=1 net=large"), ("classico_pilot", "classico=1 net=pilot")]
for seeds in ((0, 1, 2, 3), (4, 5)):
    jobs += [(f"{n}_s{s}", f"{a} seed={s}") for s in seeds for n, a in A.items()]
    jobs += [(f"{n}_s{s}", f"{a} seed={s}") for s in seeds for n, a in B.items()]
# riempitivo: seed 6-7 della griglia A (A1 fino a 3M)
jobs += [(f"{n}_s{s}", f"{a.replace(f'steps={8*M}', f'steps={3*M}').replace(ck(.5,1,2,3,4,6,8), ck(.5,1,2,3))} seed={s}") for s in (6, 7) for n, a in A.items()]
for i, (n, a) in enumerate(jobs):
    open(f"{D}/{i:03d}__{n}", "w").write(a + "\n")
tot = sum(int(a.split("steps=")[1].split()[0]) for _, a in jobs if "steps=" in a)
print(len(jobs), "job,", tot / M, "milioni di step")
