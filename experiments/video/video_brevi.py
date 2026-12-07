"""Tre video brevi (GIF + MP4) sul ragionamento dell'agente, dai dati di log_episodio.py e log_senza_previsione.py.

Uso (con la .venv di HyTwin, dalla cartella video):
    python video_brevi.py previsione   -> con e senza previsione di sole e vento, mattina 6-11
    python video_brevi.py confronto    -> RL contro classico, giornata intera accelerata
    python video_brevi.py breve        -> versione corta del video completo (render_video.py)
"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle, FancyBboxPatch

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUI)
import render_video as R

SEED = 2023
REPORT = "--report" in sys.argv          # GIF per la colonna del report (circa 670 px): caratteri grandi
FS = 1.45 if REPORT else 1.0
FIG = (13.44, 8.4) if REPORT else (12.8, 7.2)
SUFF = "_report" if REPORT else ""


def serie(steps, h0=None):
    tot = lambda key: np.array([sum(n[key] for n in s["nodes"].values()) for s in steps])
    h2 = np.array([s["h2_kg"] for s in steps])
    cum = np.cumsum([s["cost_eur"] for s in steps])
    if h0 is not None:
        cum = cum - (h2 - h0) * R.H2
    return dict(steps=steps, fc=tot("fuel_cell_kw") / 1000, el=tot("electrolyzer_kw") / 1000,
                ren=tot("renewable_kw") / 1000, h2=h2, cum=cum)


def mappa(ax, steps, i, f, meta, titolo, colore_titolo="#222", fs=1.0):
    S, sites, links = steps, meta["sites"], meta["links"]
    lon = {s: v["lon"] for s, v in sites.items()}
    lat = {s: v["lat"] for s, v in sites.items()}
    ax.cla(); ax.axis("off")
    ax.set_aspect(1 / math.cos(math.radians(42)))
    ax.set_xlim(8.3, 18.9); ax.set_ylim(37.3, 46.1)
    ax.set_title(titolo, fontsize=15 * fs, loc="left", weight="bold", color=colore_titolo)
    for lid, l in links.items():
        u = min(abs(R.lerp([s["links"][lid]["util"] for s in S], i, f)), 1)
        x = [lon[l["from"]], lon[l["to"]]]; y = [lat[l["from"]], lat[l["to"]]]
        if l["type"] == "h2_pipeline":
            ax.plot(x, y, color=R.TEAL, alpha=0.25 + 0.6 * u, lw=(3 + 10 * u) * fs, solid_capstyle="round", zorder=1)
        else:
            ax.plot(x, y, color="#666", lw=(1 + 6 * u) * fs, zorder=2)
    cmap = plt.get_cmap("Blues")
    for s, v in sites.items():
        n = lambda key: R.lerp([st["nodes"][s][key] for st in S], i, f)
        soc = n("h2_soc")
        ax.add_patch(Circle((lon[s], lat[s]), 0.42, facecolor=cmap(0.15 + 0.85 * soc), edgecolor="#333", lw=1.2 * fs, zorder=3))
        ax.text(lon[s], lat[s], f"{R.it(100 * soc)}%", ha="center", va="center", fontsize=8.5 * fs,
                color="white" if soc > 0.5 else "#222", zorder=4, weight="bold")
        ax.text(lon[s] + 0.55, lat[s] + 0.3, R.NOMI[s], fontsize=11 * fs, weight="bold", zorder=4)
        bx, by, bh = lon[s] + 0.55, lat[s] - 0.42, 0.55
        for j, (cap_kw, key, col, lab) in enumerate(((v["el_kw"], "electrolyzer_kw", R.VERDE, "EL"), (v["fc_kw"], "fuel_cell_kw", R.ARANCIO, "FC"))):
            if cap_kw <= 0:
                continue
            xx = bx + j * 0.42
            ax.add_patch(plt.Rectangle((xx, by), 0.28, bh, facecolor="none", edgecolor="#bbb", lw=0.8 * fs, zorder=3))
            ax.add_patch(plt.Rectangle((xx, by), 0.28, bh * min(n(key) / cap_kw, 1), facecolor=col, zorder=4))
            ax.text(xx + 0.14, by - 0.12, lab, ha="center", va="top", fontsize=8 * fs, color="#444")


def assi(ax, fs, x0=0, x1=24, passo=3):
    ax.set_xlim(x0, x1)
    ax.set_xticks(range(x0, x1 + 1, passo)); ax.set_xticklabels([f"{h}:00" for h in range(x0, x1 + 1, passo)], fontsize=9 * fs)
    ax.tick_params(axis="y", labelsize=9 * fs)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def salva(fig, draw, n, fps, nome):
    ani = animation.FuncAnimation(fig, draw, frames=n, interval=1000 / fps)
    plt.rcParams["animation.ffmpeg_path"] = R.FFMPEG
    out = os.path.join(QUI, "out", nome)
    ani.save(out + ".mp4", writer=animation.FFMpegWriter(fps=fps, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"]))
    ani.save(out + ".gif", writer=animation.PillowWriter(fps=fps))
    print(out, n, "fotogrammi,", round(n / fps, 1), "s")


def legenda(fig, fs, y=0.02):
    fig.text(0.02, y, "Cerchio = H2 nei serbatoi.  Barre = elettrolizzatori (EL) e fuel cell (FC) in funzione.  "
             "Spessore = flusso su linee e gasdotti.", fontsize=9 * fs, color="#555")


def previsione():
    d = json.load(open(os.path.join(QUI, "out", f"seed{SEED}.json")))
    nr = json.load(open(os.path.join(QUI, "out", f"seed{SEED}_noren.json")))
    con, senza, meta = serie(d["rl"]["steps"]), serie(nr["steps"]), d["meta"]
    i0, i1, sub, fps, fs = 36, 66, 3, 10, FS
    frames = [(i, k / sub) for i in range(i0, i1) for k in range(sub)] + [(i1 - 1, 0.0)] * (fps * 3)
    hrs = np.arange(144) / 6
    extra_h2 = con["h2"][i1 - 1] - senza["h2"][i1 - 1]
    fig = plt.figure(figsize=FIG, dpi=100, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[3.4, 1], left=0.055, right=0.96, top=0.83, bottom=0.1 if REPORT else 0.07, hspace=0.25, wspace=0.0)
    a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    a4 = a3.twinx()

    def draw(fr):
        i, f = frames[fr]
        t = (i + f) / 6
        fig.texts.clear()
        ora = f"{int(t):02d}:{int(round((t % 1) * 60)) % 60:02d}"
        fig.text(0.03, 0.94, "E se l'agente non sapesse che arriva il sole?" if REPORT else f"E se l'agente non sapesse che arriva il sole?  17 luglio, ore {ora}",
                 fontsize=19 * fs, weight="bold")
        fig.text(0.03, 0.9, f"17 luglio, ore {ora}. A destra lo stesso agente senza la previsione di sole e vento." if REPORT else "Stesso agente, stessa giornata: a destra gli togliamo solo la previsione di sole e vento.",
                 fontsize=12.5 * fs, color="#555")
        mappa(a1, con["steps"], i, f, meta, "Con la previsione", R.BLU, fs)
        mappa(a2, senza["steps"], i, f, meta, "Senza la previsione", R.ARANCIO, fs)
        a3.cla(); a4.cla()
        k = i + 1
        a3.set_title("Fuel cell in funzione (MW) e rinnovabili della rete (MW, grigio)", fontsize=12 * fs, loc="left", weight="bold")
        a4.fill_between(hrs[i0:k], 0, con["ren"][i0:k], color="#ddd", zorder=0)
        a3.plot(hrs[i0:k], con["fc"][i0:k], color=R.BLU, lw=2.6 * fs, label="con la previsione")
        a3.plot(hrs[i0:k], senza["fc"][i0:k], color=R.ARANCIO, lw=2.6 * fs, label="senza la previsione")
        a3.set_zorder(a4.get_zorder() + 1); a3.patch.set_visible(False)
        a3.set_ylim(0, 2.9 if REPORT else 2.2); a4.set_ylim(0, 6)
        assi(a3, fs, 6, 11, 1); a4.tick_params(axis="y", labelsize=9 * fs, colors="#999"); a4.spines["top"].set_visible(False)
        a3.legend(loc="upper left", fontsize=10 * fs, frameon=False, ncol=2)
        if fr >= len(frames) - fps * 3:
            fig.patches.clear()
            fig.patches.append(FancyBboxPatch((0.12, 0.4), 0.76, 0.16, boxstyle="round,pad=0.01", transform=fig.transFigure,
                                              facecolor="#fff8e6", edgecolor=R.ARANCIO, lw=1.5, zorder=10))
            fig.text(0.5, 0.48, f"Senza previsione brucia {R.it(extra_h2)} kg di H2 in più entro le 11:\n"
                     f"accende le fuel cell per un'energia che il sole avrebbe dato gratis.\n"
                     f"Giornata intera: {R.it(nr['cost_eur_h2adj'])} € invece di {R.it(d['rl']['cost_eur_h2adj'])} €.",
                     ha="center", va="center", fontsize=13 * fs, zorder=11)
        else:
            fig.patches.clear()
        legenda(fig, fs)

    salva(fig, draw, len(frames), fps, f"breve_previsione_seed{SEED}{SUFF}")


def confronto():
    d = json.load(open(os.path.join(QUI, "out", f"seed{SEED}.json")))
    D = R.carica(SEED)
    rl, cl, meta = D["rl"], D["classico"], d["meta"]
    fps, fs = 12, FS
    frames = list(range(144)) + [143] * (fps * 3)
    hrs = np.arange(144) / 6
    fig = plt.figure(figsize=FIG, dpi=100, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[3.4, 1], left=0.055, right=0.96, top=0.83, bottom=0.1 if REPORT else 0.07, hspace=0.25, wspace=0.0)
    a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    def draw(fr):
        i = frames[fr]
        fig.texts.clear()
        px = D["prezzo"][i]
        fig.text(0.03, 0.94, f"Agente RL contro controllo classico, 17 luglio, ore {i // 6:02d}:{(i % 6) * 10:02d}",
                 fontsize=19 * fs, weight="bold")
        fig.text(0.03, 0.9, ("" if REPORT else f"Prezzo medio dell'energia ora: {R.it(px, 2)} €/kWh. ") + "Di giorno l'RL usa l'H2 immagazzinato, "
                 "il classico continua a produrlo.", fontsize=12.5 * fs, color="#555")
        mappa(a1, rl["steps"], i, 0, meta, "Agente RL", R.BLU, fs)
        mappa(a2, cl["steps"], i, 0, meta, "Controllo classico", R.GRIGIO, fs)
        a3.cla()
        k = i + 1
        a3.set_title("Costo dall'inizio della giornata, contando l'H2 usato dai serbatoi (€)", fontsize=12 * fs, loc="left", weight="bold")
        a3.plot(hrs[:k], rl["cum"][:k], color=R.BLU, lw=2.6)
        a3.plot(hrs[:k], cl["cum"][:k], color=R.GRIGIO, lw=2.6)
        a3.text(0.01, 0.92, f"RL {R.it(rl['cum'][i])} €", color=R.BLU, fontsize=12 * fs, weight="bold", transform=a3.transAxes, va="top")
        a3.text(0.2, 0.92, f"classico {R.it(cl['cum'][i])} €", color=R.GRIGIO, fontsize=12 * fs, weight="bold", transform=a3.transAxes, va="top")
        a3.set_ylim(min(rl["cum"].min(), cl["cum"].min()) - 200, cl["cum"].max() * 1.15)
        assi(a3, fs)
        legenda(fig, fs)

    salva(fig, draw, len(frames), fps, f"breve_confronto_seed{SEED}{SUFF}")


def breve():
    R.MOMENTI.clear()
    R.MOMENTI.update({
        44: (2.5, "7:20. Senza previsione accenderebbe le fuel cell: con la previsione aspetta il sole delle 10."),
        48: (2.5, "8:00. Il prezzo raddoppia: l'RL usa l'H2 immagazzinato, il classico continua a produrlo."),
        143: (3.5, None),
    })
    sys.argv = ["render_video.py", "--seed", str(SEED), "--gif", "--fps", "12", "--nome", "breve_agente" + SUFF] + (["--report"] if REPORT else [])
    R.main()


if __name__ == "__main__":
    {"previsione": previsione, "confronto": confronto, "breve": breve}[sys.argv[1]]()
