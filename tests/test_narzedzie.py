import os
import subprocess
import sys
import numpy as np
import pytest
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import narzedzie


def run(*a, ok=True):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "narzedzie.py"), *map(str, a)],
                       capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert (r.returncode == 0) == ok, r.stderr
    return r.stdout + r.stderr


@pytest.mark.parametrize("opcje,sym", [([], []), (["--hf"], ["--kanal", "umiarkowany", "--snr", 25, "--odstrojenie", -40])])
def test_plik_przez_symulator(tmp_path, opcje, sym):
    d, tx, rx, out = (tmp_path / n for n in ("d.bin", "tx.wav", "rx.wav", "out.bin"))
    d.write_bytes(os.urandom(1500))
    run("nadaj", d, tx, "--poziom", 0.3, *opcje)
    run("symuluj", tx, rx, *opcje, *sym)
    txt = run("odbierz", rx, out, *opcje)
    assert out.read_bytes() == d.read_bytes()
    assert ("odstrojenie" in txt) == bool(opcje) and ("zegar" in txt) != bool(opcje)


def test_kalibracja_hf_ma_siedem_poziomow(tmp_path):
    w = tmp_path / "k.wav"
    run("kalibruj", w, "--hf")
    fr = narzedzie.ModemHF().demodulate(narzedzie.read_wav(w))
    assert [f.ncw for f in fr] == list(range(1, 8)) and all(f.ok for f in fr)


@pytest.mark.parametrize("zle", [["--hf", "--szeroki"], ["--hf", "--tryb", 7], ["--hf", "--tryb", 0, "--slowa", 5]])
def test_zle_opcje_hf(tmp_path, zle):
    (tmp_path / "d").write_bytes(b"x")
    run("nadaj", tmp_path / "d", tmp_path / "w", *zle, ok=False)
    assert not (tmp_path / "w").exists()


def test_cisza_hf_daje_czytelny_blad(tmp_path):
    narzedzie.write_wav(tmp_path / "c.wav", np.zeros(96000))
    assert "nie znaleziono żadnej ramki" in run("odbierz", tmp_path / "c.wav", tmp_path / "o", "--hf", ok=False)
