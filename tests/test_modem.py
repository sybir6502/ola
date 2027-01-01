import os
import sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fmofdm import Modem, NARROW, WIDE, MODES, ldpc
from fmofdm.channel import fm_link, DATA_NFM, MIC_NFM, DATA_9600

RADIA = [(NARROW, DATA_NFM), (NARROW, MIC_NFM), (WIDE, DATA_9600)]


@pytest.mark.parametrize("rate", list(ldpc._DEG))
def test_ldpc(rate):
    rng = np.random.default_rng(0)
    c = ldpc.get(rate)
    b = rng.integers(0, 2, c.k)
    cw = c.encode(b)
    assert c.check(cw)
    nv = 10 ** (-4.5 / 10) / (c.k / ldpc.N) / 2
    y = 1 - 2.0 * cw + rng.normal(size=ldpc.N) * nv**0.5
    got, ok, _ = c.decode(2 * y / nv)
    assert ok and (got == b).all()


@pytest.mark.parametrize("band,radio", RADIA)
@pytest.mark.parametrize("mode", range(len(MODES)))
def test_lacze_fm(band, radio, mode):
    rng = np.random.default_rng(mode)
    md = Modem(band)
    for ppm in (-100, 0, 100):
        p = rng.bytes(3 * md.chunk(mode) - 5)
        f = md.demodulate(fm_link(md.modulate(p, mode), radio, 40, ppm=ppm, rng=rng))
        assert len(f) == 1 and f[0].payload == p
        assert abs(f[0].ppm - ppm) < 20


@pytest.mark.parametrize("n", [0, 1, 92, 93, 94, 93 * 32])
def test_dlugosci(n):
    md = Modem()
    p = os.urandom(n)
    f = md.demodulate(np.concatenate([np.zeros(999), md.modulate(p, 1), np.zeros(999)]))
    assert [x.payload for x in f] == [p]


def test_za_dlugie():
    with pytest.raises(ValueError):
        Modem().modulate(bytes(93 * 32 + 1), 1)


def test_wiele_ramek_poziom_i_polaryzacja():
    md = Modem()
    ps = [os.urandom(100 * i + 10) for i in range(4)]
    x = np.concatenate([np.r_[md.modulate(p, i + 1), np.zeros(700)] for i, p in enumerate(ps)])
    for g in (1e-3, -1.0, 20.0):
        assert [f.payload for f in md.demodulate(g * x)] == ps


def test_ucieta_ramka_i_cisza():
    md = Modem()
    x = md.modulate(os.urandom(300), 1)
    assert md.demodulate(x[: len(x) // 2]) == []
    assert md.demodulate(np.zeros(48000)) == []


def test_szum_nie_daje_ramek():
    md = Modem()
    y = fm_link(np.zeros(48000 * 20) + 1e-9, DATA_NFM, -30, rng=np.random.default_rng(1))
    assert md.demodulate(y) == []
