import os
import sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fmofdm import Modem, hf
from fmofdm.hf_channel import AWGN, DISTURBED, FS, MODERATE, Path2, fading, hf_link

RX = hf.RxHF()


# ---------- symulator ----------
@pytest.mark.parametrize("spread", [0.5, 1.0])
def test_zanik_moc_i_widmo(spread):
    """Moc 1, |h|^2 o rozkładzie wykładniczym, 2 sigma widma Dopplera równe zadanemu rozrzutowi."""
    fs = 200
    h = fading(int(8000 / spread) * fs, spread, np.random.default_rng(1), fs)
    p = np.abs(h) ** 2
    assert np.mean(p) == pytest.approx(1, rel=0.05)
    assert np.mean(p < 0.1) == pytest.approx(1 - np.exp(-0.1), abs=0.015)
    S = np.abs(np.fft.fft(h)) ** 2
    f = np.fft.fftfreq(len(h), 1 / fs)
    near = np.abs(f) < 5 * spread
    assert 2 * np.sqrt(np.sum(S[near] * f[near] ** 2) / np.sum(S[near])) == pytest.approx(spread, rel=0.05)


def _ton(f, n=10 * FS):
    return np.cos(2 * np.pi * f * np.arange(n) / FS)


def test_snr_w_3000_hz():
    x = _ton(1500)
    czysty = hf_link(x, AWGN, 200, rng=np.random.default_rng(2))
    szum = hf_link(x, AWGN, 7, rng=np.random.default_rng(2)) - czysty
    S = np.abs(np.fft.rfft(szum)) ** 2 * 2 / len(szum) ** 2
    f = np.fft.rfftfreq(len(szum), 1 / FS)
    gest = S[(f > 600) & (f < 2400)].sum() / 1800
    assert 10 * np.log10(0.5 / (gest * 3000)) == pytest.approx(7, abs=0.2)


def test_odstrojenie_i_filtr():
    def szczyt(y):
        return np.argmax(np.abs(np.fft.rfft(y * np.hanning(len(y))))) * FS / len(y)
    y = hf_link(_ton(1500), AWGN, 100, offset_hz=37, rng=np.random.default_rng(0))
    assert szczyt(y) == pytest.approx(37 + 1500, abs=0.2)
    assert hf_link(_ton(100), AWGN, 300).std() < 0.01 * hf_link(_ton(1500), AWGN, 300).std()


def test_opoznienie_i_rowna_moc_sciezek():
    """Krótki impuls pasmowy: dwa echa w odstępie 20 ms, średnio równej mocy."""
    n = 2400
    x = np.hanning(n // 4) * _ton(1500, n // 4)
    e = np.zeros(2)
    rng = np.random.default_rng(3)
    for _ in range(400):
        y = hf_link(x, Path2("test", 20.0, 1.0), 200, lead=0.05, tail=0.05, rng=rng) ** 2
        e += y[2400:3000].sum(), y[2400 + 960:3000 + 960].sum()
    assert e[0] / e[1] == pytest.approx(1, abs=0.25)
    assert e.sum() / 400 == pytest.approx(np.sum(x**2), rel=0.15)


# ---------- modem ----------
@pytest.mark.parametrize("mode", range(len(hf.MODES_HF)))
def test_lacze_hf(mode):
    rng = np.random.default_rng(mode)
    for off, ppm in ((-95, -100), (0, 0), (95, 100)):
        p = rng.bytes(hf.max_cw(mode) * hf.chunk(mode) - 5)
        f = RX.demodulate(hf_link(hf.modulate(p, mode), AWGN, 30, off, ppm, rng=rng))
        assert len(f) == 1 and f[0].payload == p
        assert abs(f[0].offset_hz - off) < 1


@pytest.mark.parametrize("chan,mode,snr", [(MODERATE, 0, 12), (MODERATE, 2, 20), (DISTURBED, 2, 20), (DISTURBED, 4, 26)])
def test_zaniki(chan, mode, snr):
    rng = np.random.default_rng(5)
    for _ in range(4):
        p = rng.bytes(hf.max_cw(mode) // 2 * hf.chunk(mode))
        f = RX.demodulate(hf_link(hf.modulate(p, mode), chan, snr, rng.uniform(-80, 80), 50, rng=rng))
        assert len(f) == 1 and f[0].payload == p


@pytest.mark.parametrize("n", [0, 1, 93, 94, 93 * 16])
def test_dlugosci(n):
    p = os.urandom(n)
    f = RX.demodulate(np.concatenate([np.zeros(999), hf.modulate(p, 2), np.zeros(999)]))
    assert [x.payload for x in f] == [p]


def test_za_dlugie():
    with pytest.raises(ValueError):
        hf.modulate(bytes(93 * 16 + 1), 2)


def test_wiele_ramek_i_poziom():
    ps = [os.urandom(60 * i + 10) for i in range(4)]
    x = np.concatenate([np.r_[hf.modulate(p, i + 1), np.zeros(700)] for i, p in enumerate(ps)])
    for g in (1e-3, -1.0, 20.0):
        assert [f.payload for f in RX.demodulate(g * x)] == ps


def test_ucieta_ramka_cisza_i_szum():
    x = hf.modulate(os.urandom(300), 2)
    assert RX.demodulate(x[: len(x) // 2]) == []
    assert RX.demodulate(np.zeros(FS)) == []
    assert RX.demodulate(np.random.default_rng(1).standard_normal(20 * FS)) == []


def test_tryby_fm_i_hf_sie_nie_myla():
    p = os.urandom(90)
    assert RX.demodulate(Modem().modulate(p, 1)) == []
    assert Modem().demodulate(hf.modulate(p, 2)) == []


def test_pasmo_zajete():
    """Co najmniej 99,5% mocy mieści się w 400-2600 Hz, czyli w typowym filtrze SSB."""
    x = hf.modulate(os.urandom(1000), 2)
    S, f = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1 / FS)
    assert S[(f > 400) & (f < 2600)].sum() > 0.995 * S.sum()
