# Pierwsza próba trybu HF przez SSB

Tryb HF działał dotąd **tylko w symulatorze**. To ma być krótka próba z małą mocą, nie łączność na odległość.
Wszystkie komendy uruchamiaj w katalogu z tym plikiem. Plik WAV odtwarzasz i nagrywasz sam, a PTT włączasz ręcznie.

## 1. Zanim włączysz nadawanie

- **Oba radia stoją blisko siebie:** każde podłącz do sztucznego obciążenia i ustaw najmniejszą moc.
  Silny sygnał z bliska może uszkodzić odbiornik. Nie łącz radiów kablem antenowym.
- **Próba na antenie:** wybierz wolną częstotliwość w segmencie, który aktualny bandplan i Twoje pozwolenie
  dopuszczają dla emisji cyfrowych o szerokości ok. 2 kHz. Najpierw posłuchaj, czy jest wolna.
- **Modem nie nadaje znaku.** Podaj go fonią przed próbą i po niej.
- PTT wciśnij ok. 1 s przed odtworzeniem pliku i puść po jego zakończeniu.
- Sygnał jest ciągły i obciąża nadajnik bardziej niż mowa. Nadawaj krótko, z przerwami.

## 2. Ustawienia

| | oba radia |
|---|---|
| wstęga | ta sama po obu stronach, najlepiej USB; przy różnych nic się nie odczyta |
| częstotliwość | ta sama na skali; RIT, XIT i split wyłączone. Modem wyrówna różnicę do ±100 Hz |
| filtr SSB | co najmniej 2,4 kHz, tak by przechodziło 400-2600 Hz; bez przesunięcia pasma (IF shift, PBT) |
| wyłącz | kompresor mowy, redukcję szumu (NR), eliminator trzasków (NB), notch, korektor, VOX |
| ARW w odbiorniku | wolna albo wyłączona |

Połącz radio z kartą dźwiękową kablem lub interfejsem. W komputerze wyłącz efekty dźwiękowe, AGC i odszumianie.
Ustaw 48 kHz, 16 bitów.

## 3. Poziomy

**Odbiór:** nagrywaj do WAV (np. w Audacity). Szczyty sygnału mają być w okolicach -12 do -6 dBFS i nigdy nie dochodzić do 0.

**Nadawanie:** decyduje wskaźnik ALC.

    python3 narzedzie.py kalibruj poziomy.wav --hf

Ustaw głośność wyjścia karty na ok. 50% i nadaj plik. Ma 7 ramek, każda głośniejsza od poprzedniej.
Patrz na ALC: użyj najwyższego poziomu, przy którym ALC jeszcze **nie** reaguje.

| ramka | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| `--poziom` | 0.05 | 0.1 | 0.2 | 0.35 | 0.5 | 0.7 | 1.0 |

Jeśli ALC rusza już przy ramce 1 lub 2, ścisz kartę i powtórz. Jeśli nie rusza wcale, zwiększ głośność.
Potem sprawdź nagranie z drugiego radia:

    python3 narzedzie.py odbierz kal_rx.wav smiec.bin --hf

Liczba słów w ramce (1-7) to jej numer. SNR powinno rosnąć z poziomem i zatrzymać się najwyżej ok. 24 dB. Spadek o kilka dB przy głośniejszych ramkach
oznacza przesterowanie; wahania o 1-2 dB są normalne.
Uszkodzone słowa i ostrzeżenie na końcu są tu normalne.

## 4. Transmisja

Weź mały plik, na początek do 372 bajtów, czyli jedną ramkę ok. 8 s w najodporniejszym trybie:

    python3 narzedzie.py nadaj dane.bin tx.wav --hf --tryb 0 --poziom 0.35
    # odtwórz tx.wav przez radio, nagraj rx.wav na drugim
    python3 narzedzie.py odbierz rx.wav odebrane.bin --hf

Wstaw swój poziom z punktu 3. Porównaj: `cmp dane.bin odebrane.bin` (Linux) lub `fc /b dane.bin odebrane.bin` (Windows).
Gdy przejdzie, próbuj trybów 2, 4 i 6. Listę daje `python3 narzedzie.py tryby --hf`.

Całą drogę możesz przećwiczyć bez radia:

    python3 narzedzie.py symuluj tx.wav rx.wav --hf --snr 15 --kanal umiarkowany --odstrojenie 30

## 5. Jak czytać wynik

SNR podawane przez `odbierz` dotyczy pojedynczej nośnej i ma górną granicę, bo nadajnik celowo obcina szczyty.
Nawet przy idealnym łączu będzie to ok. 14-15 dB dla QPSK (tryby 0-2), 17 dB dla trybu 4 i 24 dB dla trybu 6.

| Objaw | Najpierw sprawdź |
|---|---|
| zgodność z preambułą < 0.27, brak ramek | tę samą wstęgę i częstotliwość, czy sygnał słychać, czy początek nie jest ucięty przez PTT |
| zgodność wysoka, ale brak ramek | ucięty koniec nagrania, `--hf` po obu stronach |
| odstrojenie bliskie ±100 Hz | dostrojenie radiów, RIT |
| SNR niskie mimo silnego sygnału | ALC, kompresor, NR, za wąski filtr |
| obcięte próbki > 0 | za wysoki poziom nagrywania |

## 6. Co odesłać

1. Nagranie `rx.wav`, **nieprzycięte, bez MP3/OGG**, razem z ok. 1 s szumu przed sygnałem.
2. Nadany `tx.wav` i plik `dane.bin` oraz nagranie kalibracji `kal_rx.wav`.
3. Cały tekst wypisany przez `narzedzie.py odbierz`.
4. Modele radiów, użyte gniazda, szerokość filtru, moc, wskazanie ALC i to, czy było sztuczne obciążenie.

Nagranie włącz po podaniu znaku, jeśli nie chcesz, żeby znak był w pliku.
