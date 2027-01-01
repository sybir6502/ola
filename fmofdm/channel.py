"""Symulator toru: audio -> nadajnik FM -> szum/zaniki -> odbiornik FM -> audio.

Modulacja i demodulacja częstotliwości są liczone naprawdę (pasmo podstawowe
192 kHz, ogranicznik, dyskryminator), więc próg FM i trzaski pojawiają się same.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.signal import firwin, fftconvolve, resample_poly, lfilter, butter, sosfilt

FS = 48000
UP = 4
FR = FS * UP


@dataclass(frozen=True)
class Radio:
    name: str
    dev: float          # dewiacja szczytowa, Hz
    ifbw: float         # szerokość filtru p.cz., Hz
    audio_lo: float
    audio_hi: float
    emphasis: bool      # preemfaza/deemfaza 750 us (gniazda mikrofon/głośnik)


DATA_NFM = Radio("gniazdo DATA, kanał 12,5 kHz", 2500, 11000, 100, 3400, False)
MIC_NFM = Radio("mikrofon/głośnik, kanał 12,5 kHz", 2500, 11000, 300, 3000, True)
DATA_9600 = Radio("gniazdo DATA 9600, kanał 25 kHz", 4000, 16000, 20, 6500, False)


@lru_cache(None)
def _lp(fc, fs, n=255):
    return firwin(n, fc, fs=fs)


def _emph(x, inverse):
    """Jednobiegunowa pre-/deemfaza 750 us z ograniczeniem powyżej 4 kHz."""
    a = np.exp(-1 / (750e-6 * FS))
    b = np.exp(-2 * np.pi * 8000 / FS)
    g = (1 - b) / (1 - a)
    if inverse:
        return lfilter([1, -b], [1, -a], x) / g / 1.0
    return lfilter([1, -a], [1, -b], x) * g


def noise_dbm(ifbw, nf=7.0):
    """Moc szumu własnego odbiornika w filtrze p.cz."""
    return -174 + 10 * np.log10(ifbw) + nf


def fm_link(audio, radio=DATA_NFM, cnr_db=20.0, ppm=0.0, doppler=0.0, drive=1.0,
            lead=0.15, tail=0.15, rng=None):
    """audio o szczycie 1,0 -> audio z odbiornika.

    cnr_db   C/N w filtrze p.cz.
    ppm      różnica zegarów kart dźwiękowych
    doppler  >0: zaniki Rayleigha o tej częstotliwości dopplerowskiej, Hz
    drive    przesterowanie wejścia (ogranicznik dewiacji tnie powyżej 1,0)
    """
    rng = rng or np.random.default_rng()
    x = np.concatenate([np.zeros(int(lead * FS)), audio, np.zeros(int(tail * FS))])
    sos = butter(2, radio.audio_lo, "high", fs=FS, output="sos")
    x = sosfilt(sos, x)
    if radio.emphasis:
        x = _emph(x, False)
        x *= 1.0 / max(np.abs(x).max(), 1e-9)   # poziom ustawiony tuż pod ogranicznikiem
    x = np.clip(x * drive, -1, 1)
    x = fftconvolve(x, _lp(radio.audio_hi, FS), "same")
    up = resample_poly(x, UP, 1)
    s = np.exp(2j * np.pi * radio.dev * np.cumsum(up) / FR)
    if doppler > 0:
        t = np.arange(len(s)) / FR
        n = 24
        f = doppler * np.cos(2 * np.pi * (np.arange(n) + rng.random()) / n)
        ph = rng.random(n) * 2 * np.pi
        h = sum(np.exp(1j * (2 * np.pi * fi * t + p)) for fi, p in zip(f, ph)) / np.sqrt(n)
        s = s * h
    hif = _lp(radio.ifbw / 2, FR, 401)
    sig = 10 ** (-cnr_db / 20) / np.sqrt(2 * np.sum(hif**2))
    s = s + sig * (rng.standard_normal(len(s)) + 1j * rng.standard_normal(len(s)))
    s = fftconvolve(s, hif, "same")
    d = np.angle(s[1:] * np.conj(s[:-1])) * FR / (2 * np.pi * radio.dev)
    y = resample_poly(d, 1, UP)
    if radio.emphasis:
        y = _emph(y, True)
    y = fftconvolve(y, _lp(radio.audio_hi, FS), "same")
    y = sosfilt(sos, y)
    if ppm:
        # inny zegar odbiornika: interpolacja na nadpróbkowanym sygnale
        u = resample_poly(y, 8, 1)
        pos = np.arange(int(len(y) / (1 + abs(ppm) * 1e-6)) - 2) * (1 + ppm * 1e-6) * 8
        y = np.interp(pos, np.arange(len(u)), u)
    return 0.3 * y
