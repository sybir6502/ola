"""Symulator kanału HF/SSB: audio -> filtr SSB -> dwie ścieżki z zanikami -> szum -> filtr SSB -> audio.

Model Wattersona: dwie ścieżki o równej średniej mocy, każda z niezależnym zanikiem Rayleigha
o gaussowskim widmie Dopplera. Parametry pochodzą z zalecenia ITU-R F.1487, załącznik 3.
"Rozrzut" to podwojone odchylenie standardowe (2 sigma) tego widma, tak jak w zaleceniu.

SNR = średnia moc sygnału po filtrze nadajnika / moc szumu w paśmie 3000 Hz.
Dla kanałów z zanikami to średnia po zanikach, a nie SNR konkretnej ramki.

Symulator nie obejmuje: ARW, trzasków atmosferycznych, zakłóceń od innych stacji,
nieliniowości wzmacniacza ani fali przyziemnej.
"""
from dataclasses import dataclass
import numpy as np
from scipy.signal import firwin, fftconvolve, hilbert, resample_poly

FS = 48000
SNR_BW = 3000.0


@dataclass(frozen=True)
class Path2:
    name: str
    delay_ms: float
    spread_hz: float      # 2 sigma; 0 = bez zaników


AWGN = Path2("AWGN (bez zaników)", 0.0, 0.0)
QUIET = Path2("średnie szerokości, spokojny", 0.5, 0.1)
MODERATE = Path2("średnie szerokości, umiarkowany", 1.0, 0.5)
DISTURBED = Path2("średnie szerokości, zaburzony", 2.0, 1.0)
NVIS = Path2("średnie szerokości, zaburzony, prawie pionowy (NVIS)", 7.0, 1.0)
CHANNELS = {"awgn": AWGN, "spokojny": QUIET, "umiarkowany": MODERATE,
            "zaburzony": DISTURBED, "nvis": NVIS}


def fading(n, spread_hz, rng, fs=FS):
    """Zespolony zanik Rayleigha o średniej mocy 1 i gaussowskim widmie mocy (2 sigma = spread_hz)."""
    sig = spread_hz / 2
    fl = 100.0 * spread_hz                          # wolna siatka, dalej interpolacja liniowa
    half = int(np.ceil(0.6 / sig * fl))
    m = int(np.ceil(n / fs * fl)) + 2
    w = rng.standard_normal((2, m + 2 * half))
    t = np.arange(-half, half + 1) / fl
    g = np.exp(-(2 * np.pi * sig * t) ** 2)          # widmo mocy exp(-f^2 / 2 sigma^2)
    g /= np.sqrt(2 * np.sum(g**2))
    slow = fftconvolve(w[0] + 1j * w[1], g, "valid")
    pos = np.arange(n) * fl / fs
    i = pos.astype(int)
    a = pos - i
    return slow[i] * (1 - a) + slow[i + 1] * a


def hf_link(audio, chan=AWGN, snr_db=20.0, offset_hz=0.0, ppm=0.0, ssb=(300.0, 2700.0),
            lead=0.15, tail=0.15, rng=None):
    """audio -> audio z odbiornika SSB.

    snr_db     SNR w 3000 Hz (definicja w nagłówku pliku)
    offset_hz  odstrojenie między stacjami: wszystkie składowe przesuwają się o tyle samo
    ppm        różnica zegarów kart dźwiękowych
    ssb        pasmo filtru w nadajniku i odbiorniku, Hz
    """
    rng = rng or np.random.default_rng()
    flt = firwin(1201, ssb, pass_zero=False, fs=FS)
    x = np.concatenate([np.zeros(int(lead * FS)), audio, np.zeros(int(tail * FS))])
    s = hilbert(fftconvolve(x, flt, "same"))
    p = np.sum(s.real**2) / max(len(audio), 1)       # średnia moc w czasie trwania ramki
    if chan.spread_hz > 0:
        d = int(round(chan.delay_ms * 1e-3 * FS))
        late = np.concatenate([np.zeros(d), s[:len(s) - d]]) if d else s
        s = (s * fading(len(s), chan.spread_hz, rng) + late * fading(len(s), chan.spread_hz, rng)) / np.sqrt(2)
    if offset_hz:
        s = s * np.exp(2j * np.pi * offset_hz * np.arange(len(s)) / FS)
    sd = np.sqrt(p * 10 ** (-snr_db / 10) * (FS / 2) / SNR_BW)
    y = fftconvolve(s.real + sd * rng.standard_normal(len(s)), flt, "same")
    if ppm:
        u = resample_poly(y, 8, 1)
        pos = np.arange(int(len(y) / (1 + abs(ppm) * 1e-6)) - 2) * (1 + ppm * 1e-6) * 8
        y = np.interp(pos, np.arange(len(u)), u)
    return y
