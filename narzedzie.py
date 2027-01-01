#!/usr/bin/env python3
"""Plik -> WAV i WAV -> plik. Do testów przez dwa radia.

  python3 narzedzie.py tryby
  python3 narzedzie.py nadaj dane.bin out.wav --tryb 3
  python3 narzedzie.py odbierz nagranie.wav odebrane.bin
  python3 narzedzie.py kalibruj poziomy.wav      (7 ramek o rosnącym poziomie)
  python3 narzedzie.py symuluj out.wav rx.wav --cnr 15
Dodaj --szeroki (po obu stronach) dla gniazda DATA 9600.
Dodaj --hf do każdego polecenia dla fal krótkich i SSB (instrukcja: PROBA_HF.md), np.
  python3 narzedzie.py odbierz nagranie.wav odebrane.bin --hf
  python3 narzedzie.py symuluj out.wav rx.wav --hf --snr 15 --kanal umiarkowany --odstrojenie 30
"""
import argparse
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from fmofdm import Modem, NARROW, WIDE, MODES
from fmofdm import channel, hf, hf_channel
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


class ModemHF:
    """Tryb HF z tymi samymi metodami co Modem, żeby polecenia były wspólne."""
    chunk, duration, net_bps, modulate = map(staticmethod, (hf.chunk, hf.duration, hf.net_bps, hf.modulate))

    def __init__(self):
        self.rx = hf.RxHF()
        self.demodulate = self.rx.demodulate


def poziom_nagrania(x):
    pk = np.abs(x).max() if len(x) else 0
    db = lambda v: 20 * np.log10(max(v, 1e-9))
    print(f"nagranie: {len(x) / FS:.1f} s, szczyt {db(pk):.1f} dBFS, RMS {db(x.std()):.1f} dBFS, "
          f"próbek obciętych {int((np.abs(x) > 0.999).sum())}", file=sys.stderr)
    return pk


def diagnoza(md, x):
    """Liczby potrzebne do szukania przyczyny, gdy odbiór się nie udaje."""
    pk = poziom_nagrania(x)
    if isinstance(md, ModemHF):
        q, off = md.rx.match(x) if pk > 0 else (0, 0)
        print(f"najlepsza zgodność z preambułą: {q:.2f} (próg wykrycia {hf.THR:.2f}), "
              f"odstrojenie ok. {off:+.0f} Hz", file=sys.stderr)
        return
    if pk > 0 and len(x) > len(md.ref):
        b = md._bandpass(x)
        q = next((t for t in np.arange(0.95, 0, -0.05) if md._sync(b, t)), 0)
        print(f"najlepsza zgodność z preambułą: {q:.2f} (próg wykrycia 0.30)", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("co", choices=["tryby", "nadaj", "odbierz", "kalibruj", "symuluj"])
    ap.add_argument("we", nargs="?")
    ap.add_argument("wy", nargs="?")
    ap.add_argument("--tryb", type=int, default=1, choices=range(len(MODES)),
                    help="numer z polecenia tryby (domyślnie 1)")
    ap.add_argument("--slowa", type=int, help=f"słów kodowych na ramkę, 1-{MAX_CW} (domyślnie 8; w trybach HF 0-2 limit jest niższy)")
    ap.add_argument("--szeroki", action="store_true")
    ap.add_argument("--poziom", type=float, default=0.5, help="szczyt sygnału w WAV, 0-1")
    ap.add_argument("--cnr", type=float, default=20)
    ap.add_argument("--ppm", type=float, default=30)
    ap.add_argument("--hf", action="store_true", help="tryb na fale krótkie i SSB")
    ap.add_argument("--snr", type=float, default=20, help="symuluj --hf: SNR w 3000 Hz")
    ap.add_argument("--kanal", default="awgn", choices=list(hf_channel.CHANNELS), help="symuluj --hf")
    ap.add_argument("--odstrojenie", type=float, default=0, help="symuluj --hf: Hz")
    a = ap.parse_args()
    if a.hf:
        if a.szeroki:
            ap.error("--szeroki dotyczy tylko FM, nie łącz go z --hf")
        if a.tryb >= len(hf.MODES_HF):
            ap.error(f"tryby HF mają numery 0-{len(hf.MODES_HF) - 1}")
        if a.slowa is None:
            a.slowa = min(8, hf.max_cw(a.tryb))
        if a.co == "nadaj" and a.slowa > hf.max_cw(a.tryb):
            ap.error(f"w trybie HF {a.tryb} --slowa może mieć najwyżej {hf.max_cw(a.tryb)}")
    a.slowa = 8 if a.slowa is None else a.slowa
    if not 1 <= a.slowa <= MAX_CW:
        ap.error(f"--slowa musi być w zakresie 1-{MAX_CW}")
    if a.co == "kalibruj" and not a.we:
        ap.error("podaj plik wyjściowy WAV")
    if a.co not in ("tryby", "kalibruj") and not (a.we and a.wy):
        ap.error("podaj plik wejściowy i wyjściowy")
    md = ModemHF() if a.hf else Modem(WIDE if a.szeroki else NARROW)
    tryby = hf.MODES_HF if a.hf else MODES
    if a.co == "tryby":
        for i, m in enumerate(tryby):
            n = min(a.slowa, hf.max_cw(i)) if a.hf else a.slowa
            print(f"{i}  {m.name:11s} {md.net_bps(i, n):6.0f} b/s netto, "
                  f"{n * md.chunk(i):5d} B w ramce {md.duration(i, n):.2f} s")
    elif a.co == "nadaj":
        data = open(a.we, "rb").read()
        sz = a.slowa * md.chunk(a.tryb)
        out = [np.zeros(FS // 2)]
        for i in range(0, max(len(data), 1), sz):
            out += [md.modulate(data[i:i + sz], a.tryb), np.zeros(FS // 20)]
        out.append(np.zeros(FS // 2))
        x = np.concatenate(out) * a.poziom
        write_wav(a.wy, x)
        print(f"{len(data)} B -> {len(x) / FS:.1f} s, tryb {tryby[a.tryb].name}")
    elif a.co == "kalibruj":
        # numer poziomu = liczba słów w ramce, więc widać go też po zgubieniu innych ramek
        t = 6                                        # oba tryby 6 to 64QAM, najczulsze na zniekształcenia
        out = [np.zeros(FS // 2)]
        for i, lev in enumerate(POZIOMY):
            out += [md.modulate(bytes(md.chunk(t) * (i + 1)), t) * lev, np.zeros(FS // 2)]
        write_wav(a.we, np.concatenate(out))
        for i, lev in enumerate(POZIOMY):
            print(f"ramka z {i + 1} słowami = --poziom {lev}")
    elif a.co == "symuluj" and a.hf:
        # SNR względem średniej mocy całego pliku, razem z ciszą na początku i końcu
        x = read_wav(a.we)
        y = hf_channel.hf_link(x, hf_channel.CHANNELS[a.kanal], a.snr, a.odstrojenie, a.ppm)
        write_wav(a.wy, 0.5 * y / max(abs(y).max(), 1e-9))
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
            koniec = f"odstrojenie {f.offset_hz:+.1f} Hz" if a.hf else f"zegar {f.ppm:+.0f} ppm"
            print(f"{f.start / FS:7.2f} s  {tryby[f.mode].name:11s} słowa {f.ncw - bad}/{f.ncw}  "
                  f"SNR {f.snr_db:4.1f} dB  {koniec}", file=sys.stderr)
        if not fr:
            sys.exit("nie znaleziono żadnej ramki")
        with open(a.wy, "wb") as fh:
            for f in fr:
                fh.write(b"".join(c for c in f.chunks if c is not None))
        if not all(f.ok for f in fr):
            sys.exit("UWAGA: część słów była uszkodzona i została pominięta")


if __name__ == "__main__":
    main()
