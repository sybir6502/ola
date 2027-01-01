#!/usr/bin/env python3
"""Pomiary w symulatorze kanału HF: odsetek straconych ramek (FER) w funkcji SNR w 3000 Hz.

  python3 bench_hf.py                    tryb HF, 100 ramek na punkt
  python3 bench_hf.py --szybki           tryb HF, 20 ramek na punkt (orientacyjnie)
  python3 bench_hf.py --punkt-odniesienia   obecny modem FM na kanale HF

Każda ramka dostaje nową realizację kanału, a przy trybie HF także losowe odstrojenie +-80 Hz
i różnicę zegarów +-60 ppm. Dla każdej pary tryb/kanał SNR spada co --krok dB,
aż FER przekroczy 30%. Ziarna losowe są stałe. Próg = najmniejsze SNR, od którego w górę
FER nie przekracza 10%. To wyniki symulatora, nie prób radiowych.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import csv
import multiprocessing as mp
import numpy as np
from fmofdm import Modem, MODES, hf
from fmofdm.hf_channel import CHANNELS, hf_link

# SNR, od którego zaczyna się krzywa (kilka dB powyżej progu z przebiegu próbnego)
START = {"awgn": [0, 3, 6, 8, 10, 14, 18], "spokojny": [8, 12, 16, 20, 24, 28, 32],
         "umiarkowany": [6, 9, 12, 17, 18, 23, 28], "zaburzony": [6, 9, 12, 16, 16, 22, 28],
         "nvis": [30] * 7}


def point_hf(a):
    mode, ch, snr, n, ncw = a
    rx = hf.RxHF()
    rng = np.random.default_rng([mode, list(CHANNELS).index(ch), int(snr * 10) + 1000, 11])
    none = bad = cw = 0
    dev = []
    for _ in range(n):
        p = rng.bytes(ncw * hf.chunk(mode))
        off = rng.uniform(-80, 80)
        fr = rx.demodulate(hf_link(hf.modulate(p, mode), CHANNELS[ch], snr, off, rng.uniform(-60, 60), rng=rng))
        if not fr:
            none += 1
            cw += ncw
            continue
        dev.append(abs(fr[0].offset_hz - off))
        bad += fr[0].payload != p
        cw += sum(c is None for c in fr[0].chunks)
    return dict(modem="HF", tryb=mode, nazwa=hf.MODES_HF[mode].name, kanal=ch, snr=snr, odstrojenie="+-80",
                ramek=n, bez_ramki=none, uszkodzone=bad, fer=(none + bad) / n, cwer=round(cw / n / ncw, 4),
                blad_hz=round(float(np.median(dev)), 2) if dev else "", net_bps=round(hf.net_bps(mode, ncw)))


def curve(a):
    mode, ch, n, step = a
    ncw, snr, out = max(1, hf.max_cw(mode) // 2), START[ch][mode], []
    while True:
        out.append(point_hf((mode, ch, snr, n, ncw)))
        if out[-1]["fer"] > 0.3 or snr < -14:
            return out
        snr -= step


def point_fm(a):
    mode, ch, snr, off, n, ncw = a
    md = Modem()
    rng = np.random.default_rng([mode, list(CHANNELS).index(ch), int(snr * 10) + 1000, int(off * 10), 12])
    none = bad = 0
    for _ in range(n):
        p = rng.bytes(ncw * md.chunk(mode))
        fr = md.demodulate(hf_link(md.modulate(p, mode), CHANNELS[ch], snr, off, rng.uniform(-60, 60), rng=rng))
        none += not fr
        bad += bool(fr) and fr[0].payload != p
    return [dict(modem="FM", tryb=mode, nazwa=MODES[mode].name, kanal=ch, snr=snr, odstrojenie=off, ramek=n,
                 bez_ramki=none, uszkodzone=bad, fer=(none + bad) / n, cwer="", blad_hz="",
                 net_bps=round(md.net_bps(mode, ncw)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--szybki", action="store_true")
    ap.add_argument("--punkt-odniesienia", action="store_true", dest="fm")
    ap.add_argument("-n", type=int, help="ramek na punkt")
    ap.add_argument("--krok", type=float, default=2)
    ap.add_argument("--kanaly", default="awgn,spokojny,umiarkowany,zaburzony")
    ap.add_argument("--tryby", default="0,1,2,3,4,5,6")
    ap.add_argument("--procesy", type=int, default=os.cpu_count())
    ap.add_argument("-o", default="wyniki_hf.csv")
    a = ap.parse_args()
    n = a.n or (20 if a.szybki else 100)
    if a.fm:
        fn = point_fm
        jobs = [(m, "awgn", 30.0, o, n, 4) for m in (0, 1, 3) for o in (0, 1, 2, 3, 5, 10, 20)]
        jobs += [(m, c, 30.0, 0, n, 4) for m in (0, 1, 3) for c in ("spokojny", "umiarkowany", "zaburzony")]
    else:
        fn = curve
        jobs = [(int(m), c, n, a.krok) for m in a.tryby.split(",")[::-1] for c in a.kanaly.split(",")]
    rows = []
    with mp.Pool(a.procesy) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, jobs), 1):
            rows += r
            best = None
            for q in r:
                if q["fer"] > 0.1:
                    break
                best = q["snr"]
            res = f"FER {r[0]['fer']:.2f} przy odstrojeniu {r[0]['odstrojenie']} Hz" if a.fm else \
                (f"próg {best:g} dB" if best is not None else "próg powyżej zakresu pomiaru")
            print(f"[{i}/{len(jobs)}] {r[0]['modem']} {r[0]['nazwa']:12s} {r[0]['kanal']:12s} {res}", flush=True)
    rows.sort(key=lambda q: (q["tryb"], q["kanal"], -q["snr"], str(q["odstrojenie"])))
    with open(a.o + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)
    os.replace(a.o + ".part", a.o)
    print(f"zapisano {a.o}")


if __name__ == "__main__":
    main()
