"""Nadajnik i odbiornik OFDM w paśmie audio (48 kHz, sygnał rzeczywisty).

Ramka: preambuła (2 symbole) | nagłówek (2 symbole BPSK, Golay) | dane (QAM + LDPC)
Każde słowo kodowe LDPC ma własną długość i CRC, więc przyszłe ARQ będzie mogło
powtarzać tylko uszkodzone słowa.
"""
import binascii
import math
from dataclasses import dataclass
import numpy as np
from scipy.signal import fftconvolve
from . import ldpc

FS = 48000
NFFT = 1024
NCP = 128
NWIN = 48               # nakładka sąsiednich symboli; bez niej preemfaza radia robi szpilki
NSYM = NFFT + NCP
NPRE = 2
NHDR = 2
MAX_CW = 32


@dataclass(frozen=True)
class Band:
    name: str
    first: int
    last: int

    @property
    def carriers(self):
        return np.arange(self.first, self.last + 1)


NARROW = Band("narrow", 8, 63)    # 375-2953 Hz, gniazda mikrofon/głośnik albo DATA 1200
WIDE = Band("wide", 8, 119)       # 375-5578 Hz, tylko płaskie gniazdo DATA 9600


@dataclass(frozen=True)
class Mode:
    name: str
    bps: int       # bity na nośną
    rate: str
    crest_db: float  # docelowy stosunek szczyt/RMS po obcinaniu


MODES = [
    Mode("BPSK 1/2", 1, "1/2", 5.0),
    Mode("QPSK 1/2", 2, "1/2", 5.0),
    Mode("QPSK 3/4", 2, "3/4", 5.5),
    Mode("16QAM 1/2", 4, "1/2", 6.0),
    Mode("16QAM 3/4", 4, "3/4", 7.0),
    Mode("64QAM 2/3", 6, "2/3", 8.0),
    Mode("64QAM 5/6", 6, "5/6", 9.0),
    Mode("256QAM 3/4", 8, "3/4", 10.0),
    Mode("256QAM 5/6", 8, "5/6", 10.5),
]


# ---------- drobne narzędzia ----------
def crc16(data: bytes) -> int:
    return binascii.crc_hqx(data, 0xFFFF)


def _prbs(n, seed):
    """LFSR x^15 + x^14 + 1, łatwy do powtórzenia w C."""
    s, out = seed, np.empty(n, np.uint8)
    for i in range(n):
        b = ((s >> 14) ^ (s >> 13)) & 1
        s = ((s << 1) | b) & 0x7FFF
        out[i] = b
    return out


_SCR = _prbs(MAX_CW * ldpc.N, 0x4A80)


def _interleaver(L):
    """Przeplot przez całą ramkę: adres = i*krok mod L, krok ~ L/złota liczba."""
    step = int(L * 0.6180339887) | 1
    while math.gcd(step, L) != 1:
        step += 2
    return (np.arange(L, dtype=np.int64) * step) % L


def _golay_table():
    """Wszystkie 4096 słów rozszerzonego kodu Golaya (24,12)."""
    w = np.arange(4096)
    r = w << 11
    for i in range(22, 10, -1):
        r = np.where((r >> i) & 1, r ^ (0xAE3 << (i - 11)), r)
    cw = (w << 11) | r
    bits = ((cw[:, None] >> np.arange(22, -1, -1)) & 1).astype(np.uint8)
    return np.concatenate([bits, (bits.sum(1) & 1)[:, None].astype(np.uint8)], 1)


_GOLAY = _golay_table()
_GOLAY_PM = 1.0 - 2.0 * _GOLAY


def _hdr_crc(v16):
    c = 0xA5
    for byte in (v16 >> 8, v16 & 255):
        c ^= byte
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 255 if c & 128 else (c << 1) & 255
    return c


def _pam(nb):
    """Poziomy PAM w kodzie Graya, indeks = bity (MSB pierwszy)."""
    M = 1 << nb
    lev = np.empty(M)
    for i in range(M):
        lev[i ^ (i >> 1)] = 2 * i - (M - 1)
    return lev


def qam_map(bits, bps):
    if bps == 1:
        return (1.0 - 2.0 * bits).astype(complex)
    h = bps // 2
    lev = _pam(h) / math.sqrt(2 * (4**h - 1) / 3)
    w = 1 << np.arange(h - 1, -1, -1)
    b = bits.reshape(-1, 2, h) @ w
    return lev[b[:, 0]] + 1j * lev[b[:, 1]]


def qam_llr(z, nv, bps):
    """LLR max-log; nv = wariancja zespolona szumu po korekcji."""
    if bps == 1:
        return 4 * z.real / nv
    h = bps // 2
    lev = _pam(h) / math.sqrt(2 * (4**h - 1) / 3)
    idx = np.arange(1 << h)
    out = np.empty((len(z), 2, h))
    for a, y in enumerate((z.real, z.imag)):
        d = (y[:, None] - lev) ** 2 / nv[:, None]
        for k in range(h):
            one = (idx >> (h - 1 - k)) & 1 == 1
            out[:, a, k] = d[:, one].min(1) - d[:, ~one].min(1)
    return out.reshape(-1)


@dataclass
class Frame:
    mode: int
    ncw: int
    start: int
    end: int
    chunks: list          # bytes albo None (słowo uszkodzone)
    snr_db: float
    ppm: float

    @property
    def ok(self):
        return all(c is not None for c in self.chunks)

    @property
    def payload(self):
        return b"".join(self.chunks) if self.ok else None


# ---------- modem ----------
class Modem:
    def __init__(self, band=NARROW, tilt_db_oct=0.0):
        """tilt_db_oct: podbicie wyższych nośnych w nadajniku (odbiornik nie musi o nim wiedzieć)."""
        self.band = band
        self.car = band.carriers
        nc = self.nc = len(self.car)
        self.pil = np.arange(3, nc, 8)
        self.dat = np.setdiff1d(np.arange(nc), self.pil)
        # preambuła: fazy Newmana = mały współczynnik szczytu
        k = np.arange(nc)
        self.pre = np.exp(1j * np.pi * k * k / nc)
        self.pilots = self.pre[self.pil]
        g = (self.car / self.car.mean()) ** (tilt_db_oct / 6.0206)
        self.gain = g / np.sqrt(np.mean(g**2))
        ref = self._tosig(np.tile(self.pre, (NPRE, 1)) * self.gain, None)
        self.ref = ref / np.linalg.norm(ref)

    # ----- pojemności -----
    def nsym_data(self, mode, ncw):
        return math.ceil(ncw * ldpc.N / (len(self.dat) * MODES[mode].bps))

    @staticmethod
    def chunk(mode):
        return ldpc.get(MODES[mode].rate).k // 8 - 3

    def duration(self, mode, ncw):
        return (NPRE + NHDR + self.nsym_data(mode, ncw)) * NSYM / FS

    def net_bps(self, mode, ncw):
        return 8 * ncw * self.chunk(mode) / self.duration(mode, ncw)

    # ----- nadajnik -----
    def _tosig(self, X, crest_db):
        """Symbole (ns, nc) -> próbki; obcinanie szczytów z filtrowaniem w dziedzinie FFT."""
        F = np.zeros((len(X), NFFT // 2 + 1), complex)
        F[:, self.car] = X
        x = np.fft.irfft(F, NFFT, axis=1) * NFFT / math.sqrt(2 * self.nc)
        if crest_db is not None:
            lim = 10 ** (crest_db / 20)
            for _ in range(4):
                G = np.fft.rfft(np.clip(x, -lim, lim), axis=1)
                F[:] = 0
                F[:, self.car] = G[:, self.car]
                x = np.fft.irfft(F, NFFT, axis=1)
        # przedrostek cykliczny + przyrostek, narożniki podniesionym cosinusem, suma z nakładką
        s = np.concatenate([x[:, -NCP:], x, x[:, :NWIN]], 1)
        up = 0.5 - 0.5 * np.cos(np.pi * (np.arange(NWIN) + 0.5) / NWIN)
        s[:, :NWIN] *= up
        s[:, -NWIN:] *= up[::-1]
        out = np.zeros(len(s) * NSYM + NWIN)
        for i, row in enumerate(s):
            out[i * NSYM:(i + 1) * NSYM + NWIN] += row
        return out

    def modulate(self, payload: bytes, mode: int) -> np.ndarray:
        """Jedna ramka audio o szczycie 1,0."""
        m = MODES[mode]
        code = ldpc.get(m.rate)
        sz = self.chunk(mode)
        parts = [payload[i:i + sz] for i in range(0, len(payload), sz)] or [b""]
        ncw = len(parts)
        if ncw > MAX_CW:
            raise ValueError(f"za dużo danych na ramkę: max {MAX_CW * sz} B w trybie {m.name}")
        cws = []
        for p in parts:
            body = bytes([len(p)]) + p.ljust(sz, b"\0")
            body += crc16(body).to_bytes(2, "big")
            cws.append(code.encode(np.unpackbits(np.frombuffer(body, np.uint8))))
        cw = np.concatenate(cws)
        tx = (cw[_interleaver(len(cw))]) ^ _SCR[: len(cw)]
        ns = self.nsym_data(mode, ncw)
        pad = ns * len(self.dat) * m.bps - len(tx)
        tx = np.concatenate([tx, _prbs(pad, 0x1234)])
        D = qam_map(tx, m.bps).reshape(ns, -1)
        X = np.empty((NPRE + NHDR + ns, self.nc), complex)
        X[:NPRE] = self.pre
        X[:, self.pil] = self.pilots
        X[NPRE:NPRE + NHDR, self.dat] = self._header_syms(mode, ncw)
        X[NPRE + NHDR:, self.dat] = D
        x = self._tosig(X * self.gain, m.crest_db)
        return x / np.abs(x).max()

    def _header_syms(self, mode, ncw):
        v = (0 << 14) | (mode << 10) | ((ncw - 1) << 4)   # wersja(2) tryb(4) ncw(6) rezerwa(4)
        v24 = (v << 8) | _hdr_crc(v)
        bits = np.concatenate([_GOLAY[v24 >> 12], _GOLAY[v24 & 4095]])
        n = NHDR * len(self.dat)
        b = bits[(np.arange(n) * 29) % 48] ^ _SCR[:n]     # powtórzenia rozrzucone po nośnych
        return qam_map(b, 1).reshape(NHDR, -1)

    # ----- odbiornik -----
    def _sync(self, x, thr):
        c = fftconvolve(x, self.ref[::-1], "valid")
        cs = np.concatenate([[0], np.cumsum(x * x)])
        e = cs[len(self.ref):] - cs[:-len(self.ref)]
        q = np.abs(c) / np.sqrt(np.maximum(e, e.max() * 1e-6 + 1e-20))
        peaks, i = [], 0
        above = np.flatnonzero(q > thr)
        while i < len(above):
            a = above[i]
            p = a + int(np.argmax(q[a:a + 2 * NSYM]))
            peaks.append(p)
            i = np.searchsorted(above, p + 2 * NSYM)
        return peaks

    def _bandpass(self, x):
        F = np.fft.rfft(x)
        f = np.fft.rfftfreq(len(x), 1 / FS)
        lo, hi = (self.car[0] - 2) * FS / NFFT, (self.car[-1] + 2) * FS / NFFT
        F[(f < lo) | (f > hi)] = 0
        return np.fft.irfft(F, len(x))

    def demodulate(self, audio, thr=0.30):
        """Znajduje i dekoduje wszystkie ramki w buforze."""
        x = np.asarray(audio, float)
        if len(x) < (NPRE + NHDR) * NSYM:
            return []
        frames, last = [], -1
        for p in self._sync(self._bandpass(x), thr):
            if p < last:
                continue
            f = self._frame(x, p)
            if f is not None:
                frames.append(f)
                last = f.end - NSYM
        return frames

    def _fft(self, x, start, n):
        pos = start + NCP - 36                      # zapas na rozrzut opóźnień z obu stron
        need = pos + (n - 1) * NSYM + NFFT
        seg = x[max(pos, 0):need]
        seg = np.pad(seg, (max(-pos, 0), max(0, need - max(pos, 0) - len(seg))))
        s = np.lib.stride_tricks.sliding_window_view(seg, NFFT)[::NSYM][:n]
        return np.fft.rfft(s, axis=1)[:, self.car]

    def _track(self, Y, H, nv, tau, rate, refine=True):
        """Śledzenie zegara z pilotów.

        W torze audio FM nie ma przesunięcia częstotliwości, jest tylko różnica zegarów:
        faza nośnej k wynosi tau*k, a tau rośnie liniowo. Najpierw pętla daje zgrubny
        przebieg, potem prosta dopasowana do całej ramki usuwa szum pętli.
        """
        kp = self.car[self.pil]
        ref = np.conj(H[self.pil] * self.pilots) / nv[self.pil]
        den = (np.abs(H[self.pil]) ** 2 / nv[self.pil] * kp**2).sum()
        n = len(Y)
        meas = np.empty(n)
        for i in range(n):
            tau += rate
            e = (Y[i, self.pil] * np.exp(-1j * tau * kp) * ref).imag
            d = float(np.clip((e * kp).sum() / den, -0.01, 0.01))
            meas[i] = tau + d
            tau += 0.3 * d
            rate += 0.03 * d
        if refine and n >= 4:
            rate, t0 = np.polyfit(np.arange(n), meas, 1)
            taus = t0 + rate * np.arange(n)
        else:
            taus = meas
        return Y * np.exp(-1j * taus[:, None] * self.car), rate

    @staticmethod
    def _smooth(v, n=9):
        k = np.ones(n)
        return np.convolve(v, k, "same") / np.convolve(np.ones(len(v)), k, "same")

    def _frame(self, x, start):
        Y = self._fft(x, start, NPRE + NHDR)
        P = Y[:NPRE] / self.pre
        H = P.mean(0)
        nv = self._smooth(np.abs(P[0] - P[1]) ** 2 / 2) + 1e-4 * np.mean(np.abs(H) ** 2)
        w = 1 / nv
        h, _ = self._track(Y[NPRE:], H, nv, 0.0, 0.0, refine=False)
        soft = (h[:, self.dat] * np.conj(H[self.dat]) * w[self.dat]).real.ravel()
        soft = soft * (1.0 - 2.0 * _SCR[: len(soft)])
        acc = np.bincount((np.arange(len(soft)) * 29) % 48, soft, 48)
        v24 = (int(np.argmax(_GOLAY_PM @ acc[:24])) << 12) | int(np.argmax(_GOLAY_PM @ acc[24:]))
        v = v24 >> 8
        if _hdr_crc(v) != (v24 & 255) or v >> 14 or v & 15:
            return None
        mode, ncw = (v >> 10) & 15, ((v >> 4) & 63) + 1
        if mode >= len(MODES) or ncw > MAX_CW:
            return None
        ns = self.nsym_data(mode, ncw)
        end = start + (NPRE + NHDR + ns) * NSYM
        if end > len(x) + NCP:
            return None                                # ramka jeszcze niekompletna

        # nagłówek jest już znany: 4 symbole odniesienia zamiast 2
        known = np.empty((NHDR, self.nc), complex)
        known[:, self.pil] = self.pilots
        known[:, self.dat] = self._header_syms(mode, ncw)
        R = np.concatenate([P, Y[NPRE:] / known])
        c = (R[1:] * np.conj(R[:-1]) / nv).sum(0)
        k, wt = self.car, np.abs(c)
        rate = np.clip((np.angle(c) * wt * k).sum() / (wt * k**2).sum(), -4e-3, 4e-3)
        t = np.arange(len(R)) - (len(R) - 1) / 2
        R = R * np.exp(-1j * rate * t[:, None] * k)
        H = R.mean(0)
        pw = np.mean(np.abs(H) ** 2)
        nv = self._smooth((np.abs(R - H) ** 2).sum(0) / (len(R) - 1)) + 1e-4 * pw

        Yd = self._fft(x, start, NPRE + NHDR + ns)[NPRE + NHDR:]
        # środek estymaty H leży (len(R)-1)/2 symboli przed ostatnim symbolem nagłówka
        Yd, rate = self._track(Yd, H, nv, rate * t[-1], rate)
        Zq = Yd / H
        nvz = nv / np.abs(H) ** 2
        # piloty: poprawka poziomu szumu, globalna i dla pojedynczych symboli (trzaski FM)
        r = np.abs(Zq[:, self.pil] - self.pilots) ** 2 / nvz[self.pil]
        nvz = nvz * np.clip(r.mean(), 0.5, None)
        r = r / max(r.mean(), 1e-9)
        sym = np.maximum((r.sum(1) + 6) / (len(self.pil) + 6), 0.8)
        m = MODES[mode]
        nvd = (sym[:, None] * nvz[self.dat]).ravel()
        llr = qam_llr(Zq[:, self.dat].ravel(), nvd, m.bps)[: ncw * ldpc.N]
        llr = llr * (1.0 - 2.0 * _SCR[: len(llr)])
        cwl = np.empty(len(llr))
        cwl[_interleaver(len(llr))] = llr
        code = ldpc.get(m.rate)
        chunks = []
        for L in cwl.reshape(ncw, ldpc.N):
            bits, _, _ = code.decode(L)
            body = np.packbits(bits).tobytes()
            good = crc16(body[:-2]) == int.from_bytes(body[-2:], "big") and body[0] <= len(body) - 3
            chunks.append(body[1:1 + body[0]] if good else None)
        snr = -10 * math.log10(np.mean(nvz))
        ppm = rate * NFFT / (2 * np.pi * NSYM) * 1e6
        return Frame(mode, ncw, start, end, chunks, snr, ppm)
