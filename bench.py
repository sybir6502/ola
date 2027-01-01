#!/usr/bin/env python3
"""Pomiar odsetka straconych ramek (FER) w funkcji C/N w symulatorze FM.

  python3 bench.py                 pełny przebieg, limit 60 min
  python3 bench.py --szybki        mniej punktów i ramek
  python3 bench.py --limit 10      przerwij po 10 minutach, zachowaj policzone punkty

Wynik trafia do wyniki.csv dopiero na końcu (w trakcie: wyniki.csv.part),
więc przerwany przebieg nie niszczy poprzednich wyników.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # równoległość jest na poziomie procesów
import argparse
import csv
import multiprocessing as mp
import sys
import time
import numpy as np
from fmofdm import Modem, NARROW, WIDE, MODES
from fmofdm.channel import fm_link, DATA_NFM, MIC_NFM, DATA_9600

SETUPS = {
    "data12": (NARROW, DATA_NFM),
    "mic12": (NARROW, MIC_NFM),
    "data25": (WIDE, DATA_9600),
}


def point(a):
    setup, mode, cnr, n, tilt, doppler, ncw = a
    band, radio = SETUPS[setup]
    md = Modem(band, tilt)
    rng = np.random.default_rng([mode, int(cnr * 10) + 1000, 7])
    lost = bad = 0
    for _ in range(n):
        p = rng.bytes(ncw * md.chunk(mode))
        y = fm_link(md.modulate(p, mode), radio, cnr, ppm=rng.uniform(-60, 60), doppler=doppler, rng=rng)
        f = md.demodulate(y)
        if not f:
            lost += 1
        elif f[0].payload != p:
            bad += 1
    return dict(setup=setup, mode=mode, name=MODES[mode].name, cnr=cnr, tilt=tilt, doppler=doppler,
                n=n, lost=lost, bad=bad, fer=(lost + bad) / n, net_bps=round(md.net_bps(mode, ncw)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--szybki", action="store_true", help="C/N co 4 dB i 10 ramek na punkt")
    ap.add_argument("--limit", type=float, default=60, help="limit czasu w minutach (domyślnie 60)")
    ap.add_argument("-n", type=int, help="ramek na punkt (domyślnie 30)")
    ap.add_argument("--cnr", help="od,do,krok w dB (domyślnie 3,33,2)")
    ap.add_argument("--setups", default="data12,mic12,data25")
    ap.add_argument("--modes", default="0,1,2,3,4,5,6,7,8")
    ap.add_argument("--tilt", type=float, default=0)
    ap.add_argument("--doppler", type=float, default=0, help="zaniki Rayleigha, Hz")
    ap.add_argument("--ncw", type=int, default=4, help="słów kodowych na ramkę")
    ap.add_argument("--procesy", type=int, default=os.cpu_count())
    ap.add_argument("-o", default="wyniki.csv")
    a = ap.parse_args()
    n = a.n or (10 if a.szybki else 30)
    lo, hi, st = map(float, (a.cnr or ("5,33,4" if a.szybki else "3,33,2")).split(","))
    # od najlepszych warunków w dół, wszystkie tryby równolegle
    jobs = [(s, int(m), float(c), n, a.tilt, a.doppler, a.ncw)
            for c in np.arange(lo, hi + 1e-9, st)[::-1]
            for s in a.setups.split(",") for m in a.modes.split(",")]
    print(f"{len(jobs)} punktów po {n} ramek, procesów: {a.procesy}, limit {a.limit:g} min", flush=True)
    t0, done, why = time.time(), 0, None
    part = a.o + ".part"
    pool = mp.Pool(a.procesy)
    with open(part, "w", newline="") as fh:
        w = None
        it = pool.imap(point, jobs)
        try:
            while done < len(jobs):
                r = it.next(timeout=max(0.01, t0 + a.limit * 60 - time.time()))
                if w is None:
                    w = csv.DictWriter(fh, r)
                    w.writeheader()
                w.writerow(r)
                fh.flush()
                done += 1
                el = time.time() - t0
                print(f"[{done:4d}/{len(jobs)}] {100 * done / len(jobs):3.0f}%  {el / 60:5.1f} min, "
                      f"zostało ok. {el / done * (len(jobs) - done) / 60:.1f} min | {r['setup']:6s} "
                      f"{r['name']:10s} C/N {r['cnr']:4.0f} dB  FER {r['fer']:.2f}", flush=True)
        except mp.TimeoutError:
            why = "limit czasu"
        except KeyboardInterrupt:
            why = "przerwane z klawiatury"
        finally:
            pool.terminate()
            pool.join()
    if why:
        print(f"\nPrzebieg NIEPEŁNY ({why}): {done}/{len(jobs)} punktów.\n"
              f"Częściowe dane są w {part}; {a.o} nie został zmieniony.")
        sys.exit(2)
    os.replace(part, a.o)
    print(f"\nGotowe w {(time.time() - t0) / 60:.1f} min: {a.o}")


if __name__ == "__main__":
    main()
