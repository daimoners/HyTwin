"""Video del ragionamento dell'agente RL su una giornata della rete grande (dati da log_episodio.py).

Uso (con la .venv di HyTwin):
    python render_video.py --seed 2023            -> out/agente_seed2023.mp4 (1920x1080, per le slide)
    python render_video.py --seed 2023 --gif      -> out/agente_seed2023.gif (960x540, per il report)

Pannelli: mappa della rete con l'agente RL (SOC, EL/FC, flussi) | cosa sa l'agente (rinnovabili,
carico, prezzo, previsione) | cosa decide (EL e FC totali, RL contro classico) | costo cumulato
contando l'H2 a 1,5 EUR/kg. Pause con didascalia sui momenti chiave.
"""
import argparse, json, math, os, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle, FancyBboxPatch

QUI = os.path.dirname(os.path.abspath(__file__))
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")   # percorso di ffmpeg, se non è nel PATH
H2 = 1.5
BLU, GRIGIO, ARANCIO, VERDE, ROSSO, TEAL = "#2a6fdb", "#8a8a8a", "#e07b24", "#3a9e5c", "#c8423b", "#2aa198"
NOMI = {"trapani": "Trapani", "cagliari": "Cagliari", "taranto": "Taranto", "napoli": "Napoli",
        "roma": "Roma", "bologna": "Bologna", "milano": "Milano"}

# momenti chiave: step -> (secondi di pausa, didascalia)
MOMENTI = {
    44: (4.5, "Ore 7:20. Senza la previsione di sole e vento l'agente accenderebbe subito le fuel cell\n"
              "di Taranto, Roma e Bologna e taglierebbe i carichi; con la previsione aspetta,\n"
              "perch\u00e9 dalle 10 arrivano quasi 5 MW di rinnovabili."),
    48: (4.5, "Ore 8:00. Il prezzo dell'energia raddoppia (da circa 0,15 a 0,30 \u20ac/kWh di media): l'agente\n"
              "spegne gli elettrolizzatori e usa l'idrogeno immagazzinato al nord, il classico continua\n"
              "a produrre H2 comprando energia."),
    143: (6.0, None),   # didascalia finale calcolata dai dati
}


def carica(seed):
    d = json.load(open(os.path.join(QUI, "out", f"seed{seed}.json")))
    res = {}
    for k in ("rl", "classico"):
        S = d[k]["steps"]
        tot = sum(s["cost_eur"] for s in S)
        h0 = S[-1]["h2_kg"] - (tot - d[k]["cost_eur_h2adj"]) / H2
        tot_n = lambda key: np.array([sum(n[key] for n in s["nodes"].values()) for s in S])
        res[k] = dict(
            steps=S,
            cum=np.cumsum([s["cost_eur"] for s in S]) - (np.array([s["h2_kg"] for s in S]) - h0) * H2,
            el=tot_n("electrolyzer_kw") / 1000, fc=tot_n("fuel_cell_kw") / 1000,
            ren=tot_n("renewable_kw") / 1000, load=tot_n("load_kw") / 1000,
            co2=sum(s["co2_kg"] for s in S), curt=tot_n("curtailed_kw").sum() / 6000,
            dh2=S[-1]["h2_kg"] - h0, finale=d[k]["cost_eur_h2adj"])
    res["meta"], res["start"] = d["meta"], d["rl"]["start"]
    res["prezzo"] = np.array([np.mean([n["price_eur_kwh"] for n in s["nodes"].values()]) for s in res["rl"]["steps"]])
    return res


def lerp(a, i, f):
    return a[i] if f == 0 or i + 1 >= len(a) else a[i] * (1 - f) + a[i + 1] * f


def it(x, nd=0):
    s = f"{x:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--gif", action="store_true")
    p.add_argument("--fps", type=int, default=None, help="solo per la GIF (default 8)")
    p.add_argument("--nome", default="agente", help="prefisso del file di uscita")
    p.add_argument("--report", action="store_true", help="GIF per la colonna del report: senza mappa, caratteri grandi")
    p.add_argument("--slide", action="store_true", help="GIF 1600x900 a tutta slide, caratteri leggibili da proiettore")
    a = p.parse_args()
    D = carica(a.seed)
    rl, cl, meta = D["rl"], D["classico"], D["meta"]
    gif = a.gif or a.report
    report = a.report
    fps, sub = (a.fps or 8, 1) if gif else (12, 5)
    size, dpi = ((9.6, 5.4), 100) if gif else ((19.2, 10.8), 100)
    fs = 0.5 if gif else 1.0          # scala dei font
    corto = report or a.slide          # titoli brevi dei pannelli
    bg = "#FAFAFA" if a.slide else "white"
    plt.rcParams["axes.facecolor"] = bg
    if a.slide:
        size, dpi, fs = (12.8, 7.2), (125 if gif else 150), 0.9
    if report:
        fps, sub, size, fs = 12, 1, (13.44, 10.5), 1.45

    # sequenza dei fotogrammi: (step, frazione, didascalia)
    frames = []
    for i in range(144):
        for k in range(sub):
            frames.append((i, k / sub, None))
        if i in MOMENTI:
            sec, txt = MOMENTI[i]
            if txt is None:
                gain = 100 * (rl["finale"] / cl["finale"] - 1)
                txt = (f"Fine giornata: RL {it(rl['finale'])} \u20ac, classico {it(cl['finale'])} \u20ac ({it(gain, 0)}%), "
                       f"CO2 {it(rl['co2'] / 1000, 1)} t contro {it(cl['co2'] / 1000, 1)} t.\n"
                       f"In cambio l'agente prende {it(-rl['dh2'])} kg di H2 dai serbatoi (il classico {it(-cl['dh2'])}) "
                       f"e taglia {it(rl['curt'], 1)} MWh di rinnovabile (il classico {it(cl['curt'], 1)}).")
            frames += [(i, 0.0, txt)] * int(sec * fps)

    fig = plt.figure(figsize=size, dpi=dpi, facecolor=bg)
    if report:
        gs = fig.add_gridspec(3, 1, left=0.07, right=0.93, top=0.86, bottom=0.2, hspace=0.6)
        ax_map = fig.add_axes([0, 0, 0.001, 0.001]); ax_map.set_visible(False)
        ax_see, ax_dec, ax_cost = (fig.add_subplot(gs[j, 0]) for j in range(3))
    else:
        gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.25], height_ratios=[1, 1, 0.8],
                              left=0.03, right=0.97, top=0.86, bottom=0.17, wspace=0.12, hspace=0.55)
        ax_map = fig.add_subplot(gs[:, 0])
        ax_see = fig.add_subplot(gs[0, 1])
        ax_dec = fig.add_subplot(gs[1, 1])
        ax_cost = fig.add_subplot(gs[2, 1])
    ax_px = ax_see.twinx()
    hours = np.arange(144) / 6
    sites, links = meta["sites"], meta["links"]
    lon = {s: v["lon"] for s, v in sites.items()}
    lat = {s: v["lat"] for s, v in sites.items()}
    cmap = plt.get_cmap("Blues")
    start = D["start"]
    giorno = f"{int(start[8:10])} luglio {start[:4]}" if start[5:7] == "07" else start[:10]

    def draw(fr):
        i, f, cap = frames[fr]
        t = (i + f) / 6
        S = rl["steps"]
        for ax in (ax_map, ax_see, ax_dec, ax_cost, ax_px):
            ax.cla()
        fig.texts.clear()
        hh, mm = int(t), int(round((t - int(t)) * 60)) % 60
        fig.text(0.03, 0.95, f"Come ragiona l'agente RL: {giorno}, ore {hh:02d}:{mm:02d}",
                 fontsize=(19 if report else 26) * fs, weight="bold")
        fig.text(0.03, 0.915, f"Rete grande, 7 siti. Prezzo medio dell'energia ora: {it(lerp(D['prezzo'], i, f), 2)} \u20ac/kWh",
                 fontsize=(13 if report else 16) * fs, color="#555")

        # --- mappa (agente RL)
        ax_map.set_aspect(1 / math.cos(math.radians(42)))
        ax_map.set_xlim(7.8, 18.6); ax_map.set_ylim(36.5, 46.4); ax_map.axis("off")
        ax_map.set_title("Agente RL sulla rete", fontsize=18 * fs, loc="left", weight="bold")
        for lid, l in links.items():
            fl = abs(lerp([s["links"][lid]["util"] for s in S], i, f))
            x = [lon[l["from"]], lon[l["to"]]]; y = [lat[l["from"]], lat[l["to"]]]
            if l["type"] == "h2_pipeline":
                ax_map.plot(x, y, color=TEAL, alpha=0.25 + 0.6 * min(fl, 1), lw=(3 + 10 * min(fl, 1)) * fs, solid_capstyle="round", zorder=1)
            else:
                ax_map.plot(x, y, color="#666", lw=(1 + 6 * min(fl, 1)) * fs, zorder=2)
        for s, v in sites.items():
            n = lambda key: lerp([st["nodes"][s][key] for st in S], i, f)
            soc = n("h2_soc")
            ax_map.add_patch(Circle((lon[s], lat[s]), 0.42, facecolor=cmap(0.15 + 0.85 * soc), edgecolor="#333", lw=1.2 * fs, zorder=3))
            ax_map.text(lon[s], lat[s], f"{it(100 * soc)}%", ha="center", va="center", fontsize=11 * fs,
                        color="white" if soc > 0.5 else "#222", zorder=4, weight="bold")
            dx = 0.55
            ax_map.text(lon[s] + dx, lat[s] + 0.32, NOMI[s], fontsize=13 * fs, weight="bold", zorder=4)
            # barre EL (verde) e FC (arancio): frazione della potenza installata
            bx, by, bh = lon[s] + dx, lat[s] - 0.42, 0.55
            for j, (cap_kw, key, col, lab) in enumerate(((v["el_kw"], "electrolyzer_kw", VERDE, "EL"), (v["fc_kw"], "fuel_cell_kw", ARANCIO, "FC"))):
                if cap_kw <= 0:
                    continue
                fr_ = min(n(key) / cap_kw, 1)
                xx = bx + j * 0.42
                ax_map.add_patch(plt.Rectangle((xx, by), 0.28, bh, facecolor="none", edgecolor="#bbb", lw=0.8 * fs, zorder=3))
                ax_map.add_patch(plt.Rectangle((xx, by), 0.28, bh * fr_, facecolor=col, zorder=4))
                ax_map.text(xx + 0.14, by - 0.12, lab, ha="center", va="top", fontsize=9 * fs, color="#444")
            c = n("curtailed_kw")
            if c > 20:
                ax_map.text(lon[s] + 0.55, lat[s] + 0.72, f"taglio {it(c)} kW", ha="left", va="bottom", fontsize=10 * fs, color=ROSSO, zorder=4)
        legenda = ("Cerchio = H2 nei serbatoi (SOC). Barre = EL e FC\nin funzione. Spessore = flusso su linee e gasdotti."
                   if a.slide else
                   "Cerchio = idrogeno nei serbatoi (SOC). Barre = elettrolizzatori (EL) e fuel cell (FC)\n"
                   "in funzione rispetto alla potenza installata. Spessore = flusso su linee e gasdotti.")
        ax_map.text(7.9, 36.55, legenda, fontsize=10.5 * fs, color="#555", va="bottom")
        ax_map.set_facecolor(bg)

        # --- cosa sa l'agente
        k = i + 1
        fut = slice(i, min(i + 37, 144))
        ax_see.set_title("Cosa sa l'agente (tratteggio = previsione, prossime 6 h)" if corto else "Cosa sa l'agente: rinnovabili e carico della rete, prezzo; tratteggio = previsione (prossime 6 h)",
                         fontsize=13 * fs, loc="left", weight="bold")
        ax_see.plot(hours[:k], rl["ren"][:k], color=VERDE, lw=2.2 * fs, label="rinnovabili (MW)")
        ax_see.plot(hours[fut], rl["ren"][fut], color=VERDE, lw=2 * fs, ls="--", alpha=0.6)
        ax_see.plot(hours[:k], rl["load"][:k], color="#444", lw=2.2 * fs, label="carico (MW)")
        ax_see.plot(hours[fut], rl["load"][fut], color="#444", lw=2 * fs, ls="--", alpha=0.6)
        ax_px.plot(hours[:k], D["prezzo"][:k], color=ROSSO, lw=1.8 * fs, label="prezzo (\u20ac/kWh)")
        ax_px.plot(hours[fut], D["prezzo"][fut], color=ROSSO, lw=1.6 * fs, ls="--", alpha=0.6)
        ax_see.set_xlim(0, 24); ax_see.set_ylim(0, max(rl["ren"].max(), rl["load"].max()) * 1.1)
        ax_px.set_ylim(0, 0.45)
        ax_see.axvline(t, color="#999", lw=1)
        ax_see.legend(loc="upper left", fontsize=10 * fs, frameon=False, ncol=2)
        ax_px.legend(loc="upper right", fontsize=10 * fs, frameon=False)

        # --- cosa decide
        ax_dec.set_title("Cosa decide: EL e FC in funzione (MW), classico tratteggiato" if corto else "Cosa decide: elettrolizzatori e fuel cell in funzione (MW), RL pieno, classico tratteggiato",
                         fontsize=13 * fs, loc="left", weight="bold")
        ax_dec.plot(hours[:k], rl["el"][:k], color=VERDE, lw=2.4 * fs, label="EL, RL")
        ax_dec.plot(hours[:k], cl["el"][:k], color=VERDE, lw=1.8 * fs, ls="--", label="EL, classico")
        ax_dec.plot(hours[:k], rl["fc"][:k], color=ARANCIO, lw=2.4 * fs, label="FC, RL")
        ax_dec.plot(hours[:k], cl["fc"][:k], color=ARANCIO, lw=1.8 * fs, ls="--", label="FC, classico")
        ax_dec.set_xlim(0, 24); ax_dec.set_ylim(0, max(cl["el"].max(), rl["el"].max(), rl["fc"].max()) * (1.6 if report else 1.35))
        ax_dec.axvline(t, color="#999", lw=1)
        ax_dec.legend(loc="upper left", fontsize=10 * fs, frameon=False, ncol=2 if report else 4)

        # --- costo cumulato
        ax_cost.set_title("Costo dall'inizio della giornata, contando l'H2 (€)" if corto else "Costo dall'inizio della giornata, contando l'H2 usato dai serbatoi (\u20ac)",
                          fontsize=13 * fs, loc="left", weight="bold")
        ax_cost.plot(hours[:k], rl["cum"][:k], color=BLU, lw=2.6 * fs)
        ax_cost.plot(hours[:k], cl["cum"][:k], color=GRIGIO, lw=2.6 * fs)
        ax_cost.text(0.01, 0.95, f"RL {it(rl['cum'][i])} \u20ac", color=BLU, fontsize=13 * fs, weight="bold", transform=ax_cost.transAxes, va="top")
        ax_cost.text(0.3 if report else 0.2, 0.95, f"classico {it(cl['cum'][i])} \u20ac", color=GRIGIO, fontsize=13 * fs, weight="bold", transform=ax_cost.transAxes, va="top")
        ax_cost.set_xlim(0, 24); ax_cost.set_ylim(min(rl["cum"].min(), cl["cum"].min()) - 200, cl["cum"].max() * 1.12)
        ax_cost.axhline(0, color="#ccc", lw=0.8)
        for ax in (ax_see, ax_dec, ax_cost):
            ax.set_xticks(range(0, 25, 3)); ax.set_xticklabels([f"{h}:00" for h in range(0, 25, 3)], fontsize=10 * fs)
            ax.tick_params(axis="y", labelsize=10 * fs)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        ax_px.tick_params(axis="y", labelsize=10 * fs, colors=ROSSO)
        ax_px.spines["top"].set_visible(False)

        if cap:
            fig.patches.clear()
            if report:
                cap = "\n".join(textwrap.fill(r, 84) for r in cap.split("\n"))
            fig.patches.append(FancyBboxPatch((0.03, 0.015), 0.94, 0.14 if report else 0.11, boxstyle="round,pad=0.006",
                                              transform=fig.transFigure, facecolor="#fff8e6", edgecolor=ARANCIO, lw=1.5 * fs, zorder=10))
            fig.text(0.045, 0.085 if report else 0.07, cap, fontsize=(12.5 if report else 15) * fs, va="center", zorder=11)
        else:
            fig.patches.clear()

    ani = animation.FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps)
    out = os.path.join(QUI, "out", f"{a.nome}_seed{a.seed}.{'gif' if gif else 'mp4'}")
    if gif:
        ani.save(out, writer=animation.PillowWriter(fps=fps))
    else:
        plt.rcParams["animation.ffmpeg_path"] = FFMPEG
        ani.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=6000, extra_args=["-pix_fmt", "yuv420p"]))
    print(out, len(frames), "fotogrammi,", round(len(frames) / fps, 1), "s")


if __name__ == "__main__":
    main()
