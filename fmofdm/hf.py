"""Tryb HF/SSB: osobna ramka OFDM, niezgodna z trybem FM z modem.py.

Ramka: preambuła (4 różne symbole) | nagłówek (4 symbole BPSK, Golay) | dane (QAM + LDPC)

Czym różni się od FM:
- odbiornik szuka i koryguje odstrojenie (domyślnie do +-100 Hz),
- piloty są rozproszone, więc kanał jest śledzony przez całą ramkę,
- odstęp ochronny ma 6 ms, a pasmo to 500-2500 Hz,
- najwolniejsze tryby powtarzają bity w różnych miejscach ramki.

Obliczenia idą w 8 kHz (FFT 256), wejście i wyjście w 48 kHz.
Filtry estymatora kanału to skończony zestaw tablic, który da się wygenerować dla C.
"""
import math
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.fft import fft as _cfft, ifft as _cifft
from scipy.signal import resample_poly
from . import ldpc
from .modem import _GOLAY, _GOLAY_PM, _SCR, _hdr_crc, _interleaver, _prbs, crc16, qam_llr, qam_map

FS = 48000
DEC = 6
FI = FS // DEC
NFFT = 256                  # 32 ms, nośne co 31,25 Hz
NCP = 48                    # 6 ms
NWIN = 8                    # nakładka sąsiednich symboli, 1 ms
NSYM = NFFT + NCP           # 38 ms
NPRE = 4
NHDR = 4
CAR = np.arange(16, 81)     # 500-2500 Hz
NC = len(CAR)
PSTEP = 4                   # odstęp pilotów po złożeniu trzech kolejnych symboli
PCYC = 3
PPOS = np.arange(0, NC, PSTEP)
MAX_CW = 32
MAX_REP_CW = 16             # ogranicza ramkę do ok. 8 s (rozjazd zegarów)

THR = 0.27                  # próg wykrycia preambuły

# założenia estymatora: opóźnienia +-3,5 ms wokół okna FFT, rozrzut Dopplera 1,5 Hz (2 sigma)
DELAY_S = 3.5e-3
SPREAD_HZ = 1.5
TAPS = 8


@dataclass(frozen=True)
class ModeHF:
    name: str
    bps: int
    rate: str
    rep: int
    crest_db: float


MODES_HF = [
    ModeHF("QPSK 1/2 x4", 2, "1/2", 4, 5.0),
    ModeHF("QPSK 1/2 x2", 2, "1/2", 2, 5.0),
    ModeHF("QPSK 1/2", 2, "1/2", 1, 5.0),
    ModeHF("QPSK 3/4", 2, "3/4", 1, 5.5),
    ModeHF("16QAM 1/2", 4, "1/2", 1, 6.0),
    ModeHF("16QAM 3/4", 4, "3/4", 1, 7.0),
    ModeHF("64QAM 2/3", 6, "2/3", 1, 8.0),
]


@dataclass
class FrameHF:
    mode: int
    ncw: int
    start: int            # próbki 48 kHz
    end: int
    chunks: list          # bytes albo None (słowo uszkodzone)
    snr_db: float         # średni SNR na nośną
    offset_hz: float

    @property
    def ok(self):
        return all(c is not None for c in self.chunks)

    @property
    def payload(self):
        return b"".join(self.chunks) if self.ok else None


# ---------- układ ramki ----------
def _pilot_mask(ns):
    """Piloty w symbolach po preambule: co 12. nośna, w każdym symbolu przesunięte o 4."""
    return (np.arange(NC) - PSTEP * (np.arange(ns)[:, None] % PCYC)) % (PSTEP * PCYC) == 0


_PRE = qam_map(_prbs(2 * NPRE * NC, 0x2A5F), 2).reshape(NPRE, NC)
_PIL = _PRE[0]
_HDR_CELLS = int((~_pilot_mask(NHDR)).sum())


def max_cw(mode):
    m = MODES_HF[mode]
    return min(MAX_CW, MAX_REP_CW * m.bps // 2 // m.rep)


def chunk(mode):
    return ldpc.get(MODES_HF[mode].rate).k // 8 - 3


def nsym_data(mode, ncw):
    m = MODES_HF[mode]
    need = math.ceil(ncw * ldpc.N * m.rep / m.bps)
    per = (~_pilot_mask(NHDR + PCYC)[NHDR:]).sum(1)
    ns = need // per.sum() * PCYC
    left = need % per.sum()
    for v in per:
        if left <= 0:
            break
        left -= v
        ns += 1
    return int(ns)


def duration(mode, ncw):
    return (NPRE + NHDR + nsym_data(mode, ncw)) * NSYM / FI


def net_bps(mode, ncw):
    return 8 * ncw * chunk(mode) / duration(mode, ncw)


# ---------- nadajnik ----------
def _tosig(X, crest_db):
    F = np.zeros((len(X), NFFT * 4 // 2 + 1), complex)     # obcinanie na 4x gęstszej siatce
    F[:, CAR] = X
    x = np.fft.irfft(F, NFFT * 4, axis=1) * NFFT * 4 / math.sqrt(2 * NC)
    lim = 10 ** (crest_db / 20)
    for _ in range(4):
        G = np.fft.rfft(np.clip(x, -lim, lim), axis=1)
        F[:] = 0
        F[:, CAR] = G[:, CAR]
        x = np.fft.irfft(F, NFFT * 4, axis=1)
    x = x[:, ::4]
    s = np.concatenate([x[:, -NCP:], x, x[:, :NWIN]], 1)
    up = 0.5 - 0.5 * np.cos(np.pi * (np.arange(NWIN) + 0.5) / NWIN)
    s[:, :NWIN] *= up
    s[:, -NWIN:] *= up[::-1]
    out = np.zeros(len(s) * NSYM + NWIN)
    for i, row in enumerate(s):
        out[i * NSYM:(i + 1) * NSYM + NWIN] += row
    return out


def _header_syms(mode, ncw):
    v = (mode << 10) | ((ncw - 1) << 4)               # układ jak w FM: wersja, tryb, ncw, rezerwa
    v24 = (v << 8) | _hdr_crc(v)
    bits = np.concatenate([_GOLAY[v24 >> 12], _GOLAY[v24 & 4095]])
    return qam_map(bits[(np.arange(_HDR_CELLS) * 29) % 48] ^ _SCR[:_HDR_CELLS], 1)


def modulate(payload: bytes, mode: int) -> np.ndarray:
    """Jedna ramka audio 48 kHz o szczycie 1,0."""
    m = MODES_HF[mode]
    code, sz = ldpc.get(m.rate), chunk(mode)
    parts = [payload[i:i + sz] for i in range(0, len(payload), sz)] or [b""]
    ncw = len(parts)
    if ncw > max_cw(mode):
        raise ValueError(f"za dużo danych na ramkę: max {max_cw(mode) * sz} B w trybie {m.name}")
    cws = []
    for p in parts:
        body = bytes([len(p)]) + p.ljust(sz, b"\0")
        body += crc16(body).to_bytes(2, "big")
        cws.append(code.encode(np.unpackbits(np.frombuffer(body, np.uint8))))
    cw = np.tile(np.concatenate(cws), m.rep)
    tx = cw[_interleaver(len(cw))] ^ _SCR[:len(cw)]
    ns = nsym_data(mode, ncw)
    mask = _pilot_mask(NHDR + ns)
    X = np.where(mask, _PIL, 0)
    hd = X[:NHDR]
    hd[~mask[:NHDR]] = _header_syms(mode, ncw)
    free = ~mask[NHDR:]
    tx = np.concatenate([tx, _prbs(int(free.sum()) * m.bps - len(tx), 0x1234)])
    X[NHDR:][free] = qam_map(tx, m.bps)
    x = resample_poly(_tosig(np.concatenate([_PRE, X]), m.crest_db), DEC, 1)
    return x / np.abs(x).max()


# ---------- estymacja kanału ----------
def _rt(dt):
    """Korelacja zaniku w czasie (widmo gaussowskie); dt w symbolach."""
    return np.exp(-2 * (np.pi * SPREAD_HZ / 2 * np.asarray(dt) * NSYM / FI) ** 2)


@lru_cache(None)
def _time_taps(off, snr):
    """Filtr Wienera w czasie; off = położenia pilotów względem symbolu."""
    o = np.array(off)
    return np.linalg.solve(_rt(o[:, None] - o) + 10 ** (-snr / 10) * np.eye(len(o)), _rt(o))


@lru_cache(None)
def _freq_matrix(src, snr):
    """Filtr Wienera w częstotliwości: nośne co `src` -> wszystkie."""
    k, p = np.arange(NC), np.arange(0, NC, src)
    r = lambda d: np.sinc(2 * DELAY_S * d * FI / NFFT)
    R = r(p[:, None] - p) + 10 ** (-snr / 10) * np.eye(len(p))
    return np.linalg.solve(R, r(p[:, None] - k)).T


def _level(snr_db):
    return int(np.clip(3 * round(snr_db / 3), -6, 30))


def _estimate(Y, snr):
    """Y: (symbole od preambuły, nośne) -> H tego samego kształtu, wariancja szumu na nośną."""
    n = len(Y)
    Lp = Y[:NPRE] * np.conj(_PRE)
    Ls = Y[NPRE:] * np.conj(_PIL)
    lev = _level(snr)
    pre = Lp @ _freq_matrix(1, lev).T
    G = np.empty((n, len(PPOS)), complex)
    own = np.zeros((n, len(PPOS)))
    for c in range(PCYC):
        cols = np.arange(c, len(PPOS), PCYC)
        sy = np.concatenate([np.arange(NPRE), np.arange(NPRE + c, n, PCYC)])
        V = np.concatenate([pre[:, PPOS[cols]], Ls[sy[NPRE:] - NPRE][:, PPOS[cols]]])
        for t in range(n):
            near = np.sort(np.argsort(np.abs(sy - t), kind="stable")[:TAPS])
            w = _time_taps(tuple(int(v) for v in sy[near] - t), lev)
            G[t, cols] = w @ V[near]
            hit = np.flatnonzero(sy[near] == t)
            if len(hit):
                own[t, cols] = w[hit[0]]
    lev2 = _level(snr + 4)                           # po wygładzeniu w czasie szum jest mniejszy
    W = _freq_matrix(PSTEP, lev2)
    H = G @ W.T
    # szum z reszt na pilotach; (1 - dźwignia) wyrównuje to, że pilot współtworzy własną estymatę
    lev_p = own * np.diag(W[PPOS])
    mask = _pilot_mask(n - NPRE)[:, PPOS]
    r = np.where(mask, np.abs(Ls[:, PPOS] - H[NPRE:, PPOS]) ** 2 / (1 - lev_p[NPRE:]), 0)
    cnt, tot = mask.sum(0), r.sum(0)
    k = np.ones(7)
    nv = np.convolve(tot, k, "same") / np.maximum(np.convolve(cnt, k, "same"), 1)
    nv = np.interp(np.arange(NC), PPOS, nv)
    nv = nv * (1 + lev_p[NPRE:][mask].mean()) + 1e-5 * np.mean(np.abs(H) ** 2)
    return H, nv


# ---------- odbiornik ----------
class RxHF:
    def __init__(self, max_offset=100.0):
        self.max_offset = max_offset
        ref = np.zeros(NPRE * NSYM, complex)
        t = np.arange(-NCP, NFFT)
        for i in range(NPRE):
            ref[i * NSYM:(i + 1) * NSYM] = _PRE[i] @ np.exp(2j * np.pi * CAR[:, None] * t / NFFT)
        self.ref = ref / np.linalg.norm(ref)

    @staticmethod
    def _analytic(x, lo, hi):
        F = np.fft.fft(x)
        f = np.fft.fftfreq(len(x), 1 / FI)
        F[(f < lo) | (f > hi)] = 0
        return 2 * np.fft.ifft(F)

    def _match(self, x):
        """Zgodność z preambułą (0-1) i najlepsze odstrojenie dla każdej próbki."""
        L = len(self.ref)
        nf = 1 << int(np.ceil(np.log2(len(x) + L)))
        X = _cfft(x.astype(np.complex64), nf)
        R = np.conj(_cfft(self.ref.astype(np.complex64), nf))
        bin_hz = FI / nf
        step = 3.0
        fs = np.arange(-math.floor(self.max_offset / step), math.floor(self.max_offset / step) + 1) * step
        m = len(x) - L + 1
        best, arg = np.zeros(m), np.zeros(m, int)
        for i, f in enumerate(fs):
            c = np.abs(_cifft(X * np.roll(R, int(round(f / bin_hz))))[:m])
            up = c > best
            best[up], arg[up] = c[up], i
        cs = np.concatenate([[0], np.cumsum(np.abs(x) ** 2)])
        e = cs[L:] - cs[:-L]
        return best / np.sqrt(np.maximum(e, e.max() * 1e-6 + 1e-20)), fs[arg]

    def _sync(self, x, thr):
        """Lista początków ramek: (próbka, odstrojenie)."""
        q, off = self._match(x)
        out, above, i = [], np.flatnonzero(q > thr), 0
        while i < len(above):
            a = above[i]
            p = a + int(np.argmax(q[a:a + NPRE * NSYM]))
            out.append((p, off[p]))
            i = np.searchsorted(above, p + NPRE * NSYM)
        return out

    @staticmethod
    def _fft(x, start, f, n):
        """Okna FFT zaczynają się w połowie odstępu ochronnego: zapas 3 ms w obie strony."""
        pos = start + NCP // 2
        idx = pos + np.arange(n)[:, None] * NSYM + np.arange(NFFT)
        seg = np.where((idx >= 0) & (idx < len(x)), x[np.clip(idx, 0, len(x) - 1)], 0)
        seg = seg * np.exp(-2j * np.pi * f * (idx - start) / FI)
        # przesunięcie okna o pół odstępu zdjęte z faz nośnych, więc ścieżki leżą wokół zera
        return np.fft.fft(seg, axis=1)[:, CAR] * np.exp(2j * np.pi * CAR * (NCP - NCP // 2) / NFFT)

    def _baseband(self, a):
        lo, hi = CAR[0] * FI / NFFT, CAR[-1] * FI / NFFT
        return self._analytic(resample_poly(a, 1, DEC), lo - self.max_offset - 40, hi + self.max_offset + 40)

    def match(self, audio):
        """Najlepsza zgodność z preambułą w nagraniu i jej odstrojenie, do diagnozy."""
        a = np.asarray(audio, float)
        if len(a) < (NPRE + NHDR) * NSYM * DEC:
            return 0.0, 0.0
        q, off = self._match(self._baseband(a))
        i = int(np.argmax(q))
        return float(q[i]), float(off[i])

    def demodulate(self, audio, thr=THR):
        """Znajduje i dekoduje wszystkie ramki w buforze 48 kHz."""
        a = np.asarray(audio, float)
        if len(a) < (NPRE + NHDR) * NSYM * DEC:
            return []
        x = self._baseband(a)
        frames, last = [], -1
        for p, f in self._sync(x, thr):
            if p < last:
                continue
            fr = self._frame(x, p, f)
            if fr is not None:
                frames.append(fr)
                last = fr.end // DEC - NSYM
        return frames

    def _frame(self, x, start, f):
        n0 = NPRE + NHDR
        # dokładniejsze odstrojenie z czterech symboli preambuły
        P = self._fft(x, start, f, NPRE) * np.conj(_PRE)
        P = P @ _freq_matrix(1, 6).T
        f += np.angle(np.sum(P[1:] * np.conj(P[:-1]))) * FI / (2 * np.pi * NSYM)
        Y = self._fft(x, start, f, n0)
        P = Y[:NPRE] * np.conj(_PRE)
        S = P @ _freq_matrix(1, 6).T
        nv0 = np.mean(np.abs(P - S) ** 2)
        snr = 10 * math.log10(max(np.mean(np.abs(S) ** 2) / nv0, 0.1))
        H, nv = _estimate(Y, snr)
        free = ~_pilot_mask(NHDR)
        soft = (Y[NPRE:] * np.conj(H[NPRE:]) / nv).real[free] * (1.0 - 2.0 * _SCR[:_HDR_CELLS])
        acc = np.bincount((np.arange(_HDR_CELLS) * 29) % 48, soft, 48)
        v24 = (int(np.argmax(_GOLAY_PM @ acc[:24])) << 12) | int(np.argmax(_GOLAY_PM @ acc[24:]))
        v = v24 >> 8
        mode, ncw = (v >> 10) & 15, ((v >> 4) & 63) + 1
        if _hdr_crc(v) != (v24 & 255) or v >> 14 or v & 15 or mode >= len(MODES_HF) or ncw > max_cw(mode):
            return None
        m = MODES_HF[mode]
        n = n0 + nsym_data(mode, ncw)
        if start + n * NSYM > len(x) + NCP:
            return None                               # ramka jeszcze niekompletna

        # resztkowe odstrojenie z całej ramki: obrót tego samego pilota po trzech symbolach
        Y = self._fft(x, start, f, n)
        D = np.where(_pilot_mask(n - NPRE), Y[NPRE:] * np.conj(_PIL), 0)
        c = np.sum(D[PCYC:] * np.conj(D[:-PCYC]))
        f += np.angle(c) * FI / (2 * np.pi * NSYM * PCYC)
        Y = self._fft(x, start, f, n)
        for _ in range(2):
            H, nv = _estimate(Y, snr)
            snr = 10 * math.log10(np.mean(np.abs(H) ** 2 / nv))

        free = ~_pilot_mask(n - NPRE)
        free[:NHDR] = False
        h = H[NPRE:][free]
        g = np.maximum(np.abs(h) ** 2, 1e-12)
        nvz = np.broadcast_to(nv, free.shape)[free] / g
        L = ncw * ldpc.N * m.rep
        llr = qam_llr(Y[NPRE:][free] * np.conj(h) / g, nvz, m.bps)[:L] * (1.0 - 2.0 * _SCR[:L])
        cwl = np.empty(L)
        cwl[_interleaver(L)] = llr
        code, chunks = ldpc.get(m.rate), []
        for l in cwl.reshape(m.rep, ncw, ldpc.N).sum(0):
            bits, _, _ = code.decode(l)
            body = np.packbits(bits).tobytes()
            good = crc16(body[:-2]) == int.from_bytes(body[-2:], "big") and body[0] <= len(body) - 3
            chunks.append(body[1:1 + body[0]] if good else None)
        return FrameHF(mode, ncw, start * DEC, (start + n * NSYM) * DEC, chunks, snr, f)
