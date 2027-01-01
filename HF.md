# Tryb HF/SSB: prototyp

Osobny tryb modemu na fale krótkie. Ramki FM się nie zmieniły, a oba tryby są ze sobą niezgodne.

**Stan:** sprawdzony wyłącznie w symulatorze (`fmofdm/hf_channel.py`). Nie był używany na żadnym radiu.
Pliki WAV robi `narzedzie.py` z opcją `--hf`; próbę na radiach opisuje [PROBA_HF.md](PROBA_HF.md).

## Dlaczego obecny modem nie wystarcza

Modem FM na symulowanym łączu SSB, SNR 30 dB w 3000 Hz, 30 ramek na punkt, 4 słowa na ramkę:

| warunki | BPSK 1/2 | QPSK 1/2 | 16QAM 1/2 |
|---|---|---|---|
| bez zaników, odstrojenie 0 Hz | 0% | 0% | 0% |
| bez zaników, odstrojenie 1, 2, 3, 5, 10 lub 20 Hz | 100% | 100% | 100% |
| kanał spokojny, 0 Hz | 10% | 7% | 0% |
| kanał umiarkowany, 0 Hz | 83% | 83% | 93% |
| kanał zaburzony, 0 Hz | 100% | 97% | 97% |

W tabeli jest odsetek straconych ramek. Wystarcza 1 Hz odstrojenia, żeby stracić wszystkie.

## Co jest inaczej

| | FM (wąski) | HF |
|---|---|---|
| pasmo | 375-2953 Hz | 500-2500 Hz |
| odstęp nośnych | 46,9 Hz | 31,25 Hz |
| odstęp ochronny | 2,7 ms | 6 ms |
| symbol | 24 ms | 38 ms |
| odstrojenie | nie jest korygowane | szukane w zakresie ±100 Hz |
| kanał | mierzony na początku ramki | śledzony przez całą ramkę |
| obliczenia | 48 kHz, FFT 1024 | 8 kHz, FFT 256 |

Bez zmian zostały: kod LDPC (te same macierze i ziarno), przeplot, CRC każdego słowa, QAM i nagłówek Golaya.
Dwa najwolniejsze tryby powtarzają każdy bit 2 lub 4 razy w różnych miejscach ramki.

## Wyniki w symulatorze

| tryb | b/s netto | bez zaników | spokojny | umiarkowany | zaburzony |
|---|---|---|---|---|---|
| QPSK 1/2 x4 | 350 | −4 dB | 2 dB | 0 dB | 2 dB |
| QPSK 1/2 x2 | 699 | −1 dB | 4 dB | 3 dB | 3 dB |
| QPSK 1/2 | 1398 | 2 dB | 8 dB | 6 dB | 6 dB |
| QPSK 3/4 | 2120 | 6 dB | 14 dB | 13 dB | 12 dB |
| 16QAM 1/2 | 2797 | 8 dB | 16 dB | 12 dB | 12 dB |
| 16QAM 3/4 | 4241 | 12 dB | 20 dB | 17 dB | 18 dB |
| 64QAM 2/3 | 5398 | 16 dB | 22 dB | 22 dB | 22 dB |

Próg to najmniejsze zmierzone SNR, od którego w górę traci się najwyżej 10% ramek. Jak to czytać:

- **SNR** to średnia moc sygnału do mocy szumu w **3000 Hz**, uśredniona po zanikach.
- Na punkt przypada 100 ramek, a siatka ma krok 2 dB. Przy FER 10% z 100 ramek 95-procentowy przedział
  to ok. 6-17%, więc próg jest pewny do mniej więcej ±2 dB.
- Każda ramka ma nową realizację kanału, losowe odstrojenie do ±80 Hz i różnicę zegarów do ±60 ppm.
- Ramka trwa ok. 4 s (64QAM: ok. 3 s). Prędkość obejmuje preambułę, nagłówek i CRC, ale nie przerwy
  między ramkami ani potwierdzenia, bo ARQ jeszcze nie ma.
- Przy 10% strat rzeczywisty przepływ jest o tyle mniejszy.

Kanały według zalecenia [ITU-R F.1487](https://www.itu.int/rec/R-REC-F.1487), załącznik 3: dwie równe ścieżki z zanikami Rayleigha.

| kanał | opóźnienie ścieżek | rozrzut Dopplera (2 sigma) |
|---|---|---|
| spokojny | 0,5 ms | 0,1 Hz |
| umiarkowany | 1 ms | 0,5 Hz |
| zaburzony | 2 ms | 1 Hz |
| NVIS zaburzony | 7 ms | 1 Hz |

## Ograniczenia

- **NVIS zaburzony nie działa.** 7 ms przekracza odstęp ochronny: przy 30 dB stracone było 55% ramek
  w najwolniejszym trybie i 95-100% w pozostałych (20 ramek na punkt). Potrzebny byłby tryb z dłuższym odstępem.
- Symulator nie obejmuje ARW, trzasków, obcych stacji ani nieliniowości wzmacniacza. Na prawdziwym paśmie
  będzie gorzej, a o ile, pokaże dopiero próba.
- Zalecenie każe mierzyć przez 3000 odwrotności rozrzutu Dopplera (np. 6000 s dla 0,5 Hz). Tutaj punkt to
  ok. 400 s, ale ze 100 niezależnymi realizacjami kanału, więc to nie jest pomiar zgodny z procedurą ITU-R.
- Zegar nie jest osobno korygowany. Dlatego ramka ma najwyżej ok. 8 s.

## Przenoszenie na C

- FFT 256 i próbkowanie 8 kHz. Filtry estymatora kanału to tablice stałych dla skończonego zestawu położeń
  pilotów i poziomów SNR; w Pythonie są liczone przy pierwszym użyciu.
- Odbiornik przechowuje teraz całą ramkę i dwa razy poprawia estymatę. Pamięć i czas na Cortex-M nie były liczone.
- Najdroższe jest szukanie preambuły: 67 wartości odstrojenia co 3 Hz. W C trzeba je będzie zrobić oszczędniej.

## Odtworzenie

    python3 -m pytest -q tests/test_hf.py
    python3 bench_hf.py --punkt-odniesienia -n 30 -o fm_na_hf.csv     # ok. 0,5 min na 4 rdzeniach
    python3 bench_hf.py --szybki --krok 4 -o szybkie_hf.csv           # orientacyjnie
    python3 bench_hf.py -o wyniki_hf.csv                              # tabela wyżej, ok. 20-25 min na 4 rdzeniach
    python3 bench_hf.py --kanaly nvis -n 20 -o nvis.csv

Ziarna losowe są stałe.
