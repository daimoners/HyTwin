"""Estrae dai train_log.txt: ep_rew_mean per tappe, explained_variance, value_loss, std finali, durata."""
import re, glob, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "output/t3_scala"
marks = [23040, 50688, 101376, 149760, 200448, 250560, 299520]
for f in sorted(glob.glob(f"{OUT}/*/train_log.txt")):
    txt = open(f).read()
    blocks = txt.split("rollout/")[1:]
    rows = []
    for b in blocks:
        g = lambda k: (re.search(rf"{k}\s*\|\s*([-\d.e+]+)", b) or [None, None])[1]
        rows.append({k: g(k) for k in ("ep_rew_mean", "total_timesteps", "explained_variance", "value_loss", "std", "approx_kl")})
    curve = []
    for m in marks:
        r = min(rows, key=lambda r: abs(int(r["total_timesteps"]) - m))
        curve.append(f"{float(r['ep_rew_mean']):.0f}")
    last = rows[-5:]
    avg = lambda k: sum(float(r[k]) for r in last if r[k]) / max(1, sum(1 for r in last if r[k]))
    dur = (re.search(r"durata_s (\d+)", txt) or [None, "?"])[1]
    print(f"{f.split('/')[-2]:10s} rew@[23k..300k]: {' '.join(curve):45s} | ultimi 5: expl_var {avg('explained_variance'):.2f} value_loss {avg('value_loss'):.3g} std {avg('std'):.2f} kl {avg('approx_kl'):.4f} | {dur}s")
