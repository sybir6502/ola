#!/usr/bin/env python3
"""wyniki.csv -> tabela progów i wykres.png.  Użycie: python3 wykres.py [plik.csv]

Próg = najmniejsze zmierzone C/N, od którego w górę FER nie przekracza 10%.
"""
import csv
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OPIS = {"data12": ("DATA, kanał 12,5 kHz", "#257de0"), "mic12": ("mikrofon/głośnik, 12,5 kHz", "#f47230"),
        "data25": ("DATA 9600, kanał 25 kHz", "#00b894")}
src = sys.argv[1] if len(sys.argv) > 1 else "wyniki.csv"
rows = list(csv.DictReader(open(src)))
if not rows:
    sys.exit(f"{src}: brak danych")
fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
for s in dict.fromkeys(r["setup"] for r in rows):
    name, col = OPIS[s]
    mine = [r for r in rows if r["setup"] == s]
    best = {}
    for r in mine:
        c = float(r["cnr"])
        best[c] = max(best.get(c, 0), (1 - float(r["fer"])) * float(r["net_bps"]) / 1000)
    cn = sorted(best)
    ax.plot(cn, [best[c] for c in cn], color=col, lw=2, label=name)
    print("\n" + name)
    for m in sorted({int(r["mode"]) for r in mine}):
        pts = sorted(((float(r["cnr"]), float(r["fer"])) for r in mine if int(r["mode"]) == m), reverse=True)
        one = next(r for r in mine if int(r["mode"]) == m)
        thr = None
        for c, f in pts:
            if f > 0.1:
                break
            thr = c
        print(f"  {one['name']:11s} {one['net_bps']:>6s} b/s   " +
              (f"C/N >= {thr:g} dB" if thr is not None else "próg powyżej zakresu pomiaru"))
ax.set_title("Przepływność netto najlepszego trybu (symulacja)", loc="left", color="#191919")
ax.set_xlabel("C/N w filtrze p.cz. [dB]", color="#666666")
ax.set_ylabel("kb/s", color="#666666")
ax.tick_params(colors="#666666")
ax.set_ylim(0)
ax.grid(color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, labelcolor="#191919")
fig.tight_layout()
fig.savefig("wykres.png")
print("\nzapisano wykres.png")
