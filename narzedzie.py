#!/usr/bin/env python3
"""Plik -> WAV i WAV -> plik. Do testów przez dwa radia.

  python3 narzedzie.py tryby
  python3 narzedzie.py nadaj dane.bin out.wav --tryb 3
  python3 narzedzie.py odbierz nagranie.wav odebrane.bin
  python3 narzedzie.py kalibruj poziomy.wav      (7 ramek o rosnącym poziomie)
  python3 narzedzie.py symuluj out.wav rx.wav --cnr 15
Dodaj --szeroki (po obu stronach) dla gniazda DATA 9600.
"""
import argparse
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from fmofdm import Modem, NARROW, WIDE, MODES
from fmofdm import channel
from fmofdm.modem import FS, MAX_CW


def read_wav(path):
    fs, x = wavfile.read(path)
    full = {"i": lambda d: np.iinfo(d).max, "u": lambda d: 128, "f": lambda d: 1}[x.dtype.kind](x.dtype)
    x = (x.astype(float) - (128 if x.dtype.kind == "u" else 0)) / full
    if x.ndim > 1:                                   # z kanałów bierzemy głośniejszy
        x = x[:, np.argmax(x.std(0))]
    if fs != FS:
        g = np.gcd(fs, FS)
        x = resample_poly(x, FS // g, fs // g)
    return x


def write_wav(path, x):
    wavfile.write(path, FS, (np.clip(x, -1, 1) * 32767).astype(np.int16))


POZIOMY = [0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]


def diagnoza(md, x):
    """Liczby potrzebne do szukania przyczyny, gdy odbiór się nie udaje."""
    pk = np.abs(x).max() if len(x) else 0
    db = lambda v: 20 * np.log10(max(v, 1e-9))
    print(f"nagranie: {len(x) / FS:.1f} s, szczyt {db(pk):.1f} dBFS, RMS {db(x.std()):.1f} dBFS, "
          f"próbek obciętych {int((np.abs(x) > 0.999).sum())}", file=sys.stderr)
    if pk > 0 and len(x) > len(md.ref):
        b = md._bandpass(x)
        q = next((t for t in np.arange(0.95, 0, -0.05) if md._sync(b, t)), 0)
        print(f"najlepsza zgodność z preambułą: {q:.2f} (próg wykrycia 0.30)", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("co", choices=["tryby", "nadaj", "odbierz", "kalibruj", "symuluj"])
    ap.add_argument("we", nargs="?")
    ap.add_argument("wy", nargs="?")
    ap.add_argument("--tryb", type=int, default=1, choices=range(len(MODES)))
    ap.add_argument("--slowa", type=int, default=8, help=f"słów kodowych na ramkę, 1-{MAX_CW}")
    ap.add_argument("--szeroki", action="store_true")
    ap.add_argument("--poziom", type=float, default=0.5, help="szczyt sygnału w WAV, 0-1")
    ap.add_argument("--cnr", type=float, default=20)
    ap.add_argument("--ppm", type=float, default=30)
    a = ap.parse_args()
    if not 1 <= a.slowa <= MAX_CW:
        ap.error(f"--slowa musi być w zakresie 1-{MAX_CW}")
    if a.co == "kalibruj" and not a.we:
        ap.error("podaj plik wyjściowy WAV")
    if a.co not in ("tryby", "kalibruj") and not (a.we and a.wy):
        ap.error("podaj plik wejściowy i wyjściowy")
    md = Modem(WIDE if a.szeroki else NARROW)
    if a.co == "tryby":
        for i, m in enumerate(MODES):
            print(f"{i}  {m.name:11s} {md.net_bps(i, a.slowa):6.0f} b/s netto, "
                  f"{a.slowa * md.chunk(i):5d} B w ramce {md.duration(i, a.slowa):.2f} s")
    elif a.co == "nadaj":
        data = open(a.we, "rb").read()
        sz = a.slowa * md.chunk(a.tryb)
        out = [np.zeros(FS // 2)]
        for i in range(0, max(len(data), 1), sz):
            out += [md.modulate(data[i:i + sz], a.tryb), np.zeros(FS // 20)]
        out.append(np.zeros(FS // 2))
        x = np.concatenate(out) * a.poziom
        write_wav(a.wy, x)
        print(f"{len(data)} B -> {len(x) / FS:.1f} s, tryb {MODES[a.tryb].name}")
    elif a.co == "kalibruj":
        # numer poziomu = liczba słów w ramce, więc widać go też po zgubieniu innych ramek
        out = [np.zeros(FS // 2)]
        for i, lev in enumerate(POZIOMY):
            out += [md.modulate(bytes(md.chunk(6) * (i + 1)), 6) * lev, np.zeros(FS // 2)]
        write_wav(a.we, np.concatenate(out))
        for i, lev in enumerate(POZIOMY):
            print(f"ramka z {i + 1} słowami = --poziom {lev}")
    elif a.co == "symuluj":
        r = channel.DATA_9600 if a.szeroki else channel.DATA_NFM
        x = read_wav(a.we)
        write_wav(a.wy, channel.fm_link(x / max(abs(x).max(), 1e-9), r, a.cnr, ppm=a.ppm))
    else:
        x = read_wav(a.we)
        diagnoza(md, x)
        fr = md.demodulate(x)
        for f in fr:
            bad = sum(c is None for c in f.chunks)
            print(f"{f.start / FS:7.2f} s  {MODES[f.mode].name:11s} słowa {f.ncw - bad}/{f.ncw}  "
                  f"SNR {f.snr_db:4.1f} dB  zegar {f.ppm:+.0f} ppm", file=sys.stderr)
        if not fr:
            sys.exit("nie znaleziono żadnej ramki")
        with open(a.wy, "wb") as fh:
            for f in fr:
                fh.write(b"".join(c for c in f.chunks if c is not None))
        if not all(f.ok for f in fr):
            sys.exit("UWAGA: część słów była uszkodzona i została pominięta")


if __name__ == "__main__":
    main()
