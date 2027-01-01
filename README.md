# fmofdm: modem OFDM do radia FM, etap 1

Wzorzec w Pythonie przed przeniesieniem na C i mikrokontroler. Własny protokół, **niezgodny z VARA FM**.

**Stan:** sprawdzony wyłącznie w symulatorze. Na prawdziwych radiach jeszcze nie był używany.
Nie ma jeszcze ARQ, KISS ani pracy na żywo z karty dźwiękowej; są pliki WAV.

**Wyniki pomiarów:** w paczce ich nie ma. Starą tabelę i wykres usunąłem, bo pochodziły sprzed
wygładzenia przejść między symbolami i mogły zostać częściowo nadpisane. Odtworzysz je sam (niżej).

**Fale krótkie:** osobny prototyp trybu HF/SSB, też tylko z symulatora, opisuje [HF.md](HF.md),
a pierwszą próbę przez SSB [PROBA_HF.md](PROBA_HF.md).

## Instalacja

    python3 -m venv venv
    . venv/bin/activate            # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    python3 -m pytest -q tests     # powinno być: 74 passed

Wszystkie komendy uruchamiaj w katalogu z tym plikiem.

## Odtworzenie pomiarów

Pełny przebieg i wykres:

    python3 bench.py --cnr 3,33,2 -n 30 --ncw 4 --limit 60 -o wyniki.csv
    python3 wykres.py wyniki.csv

Szybki przebieg (C/N co 4 dB, 10 ramek na punkt):

    python3 bench.py --szybki --limit 10 -o szybkie.csv
    python3 wykres.py szybkie.csv

Szybki trwał 1,4 min na dwóch rdzeniach; pełny ma 6 razy więcej ramek, czyli ok. 9 min (szacunek).
Ziarna losowe są stałe. Po przekroczeniu limitu lub Ctrl+C policzone punkty zostają
w `*.csv.part`, a wcześniejszy plik wynikowy jest nietknięty.
Z 10 ramek na punkt próg jest tylko orientacyjny. Zaniki: `--doppler 1`.

## Pierwsza próba na dwóch radiach

### 1. Przygotowanie
- Oba radia blisko siebie: najmniejsza moc, najlepiej sztuczne obciążenia, wolna częstotliwość
  simpleksowa dopuszczona w bandplanie do emisji cyfrowych.
- **Modem nie nadaje znaku.** Podaj go fonią przed próbą i po niej.
- Wyłącz CTCSS/DCS, redukcję szumu, kompresor, VOX i oszczędzanie baterii. Blokadę szumów otwórz.
- Połącz radio z kartą dźwiękową kablem lub interfejsem. Nie używaj głośnika i mikrofonu „przez powietrze”.
- W komputerze wyłącz efekty dźwiękowe, AGC i odszumianie. Ustaw 48 kHz, 16 bitów.
- PTT włączasz ręcznie. Przycisk wciśnij ok. 1 s przed odtworzeniem pliku.

### 2. Poziom odbioru
Nagrywaj w dowolnym programie (np. Audacity) do WAV. Otwarty szum bez sygnału ma zwykle najwyższy
poziom: ustaw go tak, żeby szczyty były w okolicach -12 do -6 dBFS i nigdy nie dochodziły do 0.

### 3. Poziom nadawania
Ustaw głośność wyjścia karty na ok. 50% i zacznij od:

    python3 narzedzie.py kalibruj poziomy.wav

Nadaj plik, nagraj go na drugim radiu i sprawdź:

    python3 narzedzie.py odbierz kal_rx.wav smiec.bin

Plik ma 7 ramek o coraz wyższym poziomie. Liczba słów w ramce (1-7) to numer poziomu:

| słów | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| `--poziom` | 0.05 | 0.1 | 0.2 | 0.35 | 0.5 | 0.7 | 1.0 |

Patrz tylko na **SNR**; uszkodzone słowa i ostrzeżenie na końcu są tu normalne.
SNR rośnie z poziomem, a po przesterowaniu radia zaczyna spadać. Wybierz poziom z najwyższym SNR.
Jeśli najlepszy jest 1 lub 2, zmniejsz głośność karty i powtórz. Jeśli 7, zwiększ ją.

### 4. Transmisja: QPSK 1/2 (tryb 1)

    python3 narzedzie.py nadaj dane.bin tx.wav --tryb 1 --poziom 0.35
    # odtwórz tx.wav przez radio, nagraj rx.wav na drugim
    python3 narzedzie.py odbierz rx.wav odebrane.bin

Wstaw swój poziom z punktu 3. Weź plik ok. 1-2 kB (2 kB to ok. 10 s nadawania).
Porównaj: `cmp dane.bin odebrane.bin` (Linux) lub `fc /b dane.bin odebrane.bin` (Windows).

Gdy przejdzie, próbuj kolejno trybów 3, 4, 5 i 6. Wąskie pasmo działa na gniazdach
mikrofon/głośnik i DATA. `--szeroki` (po obu stronach) tylko na płaskim DATA 9600 i w kanale 25 kHz.
Listę trybów daje `python3 narzedzie.py tryby`.

### 5. Jak czytać wynik

| Objaw | Najpierw sprawdź |
|---|---|
| zgodność z preambułą < 0.30, brak ramek | czy w nagraniu w ogóle słychać sygnał, czy początek nie jest ucięty przez PTT lub blokadę |
| zgodność wysoka, ale brak ramek | ucięty koniec nagrania, `--szeroki` tylko po jednej stronie |
| ramki są, SNR < ok. 8 dB | poziom nadawania (punkt 3), filtry i redukcja szumu w radiu |
| obcięte próbki > 0 | za wysoki poziom nagrywania |
| zegar powyżej ok. ±150 ppm | karta dźwiękowa albo przeliczanie częstotliwości w systemie |

### 6. Co odesłać, gdyby się nie udało
1. Nagranie `rx.wav`, **nieprzycięte, bez MP3/OGG**, razem z ok. 1 s szumu przed sygnałem.
2. Nadany `tx.wav` i plik `dane.bin`.
3. Nagranie kalibracji `kal_rx.wav`.
4. Cały tekst wypisany przez `narzedzie.py odbierz`.
5. Modele radiów, użyte gniazda, szerokość kanału (12,5/25 kHz), interfejs i karta dźwiękowa, poziomy głośności.

Gdy pliki są duże, najważniejszy jest punkt 1.

## Pliki
- `fmofdm/modem.py` – ramka, modulator, synchronizacja, demodulator
- `fmofdm/ldpc.py` – kod LDPC; `python3 -m fmofdm.ldpc` wypisuje tablice dla C
- `fmofdm/channel.py` – symulator toru FM
- `fmofdm/hf.py`, `fmofdm/hf_channel.py`, `bench_hf.py` – tryb HF, symulator kanału HF i jego pomiary
- `narzedzie.py` – plik/WAV, kalibracja, symulacja
- `bench.py`, `wykres.py` – pomiary
- `tests/` – testy
