# Lab 09 — Klasyfikacja klatek nagrania gotowymi modelami

Porównanie klasyfikatorów ImageNet-1K **ResNet-50** i **MobileNetV3-Large** (wagi `IMAGENET1K_V2`) na kolejnych klatkach filmu:
- zgodność etykiety top-1 z adnotacją odcinków na osi czasu,
- przepustowość całego potoku (odczyt → preprocessing → inferencja → napis → zapis),
- inferencja co N klatek (N = 1, 2, 4, 8) i opóźnienie zmiany etykiety.

**Sprawozdanie:** [`sprawozdanie.md`](sprawozdanie.md)

## Zawartość

| Ścieżka | Opis |
|---|---|
| `lab09_klasyfikacja_klatek.ipynb` | notatnik z całym potokiem (Colab, GPU) |
| `sprawozdanie.md` | sprawozdanie wg szablonu |
| `wyniki/statystyki_filmu.json`, `wyniki/adnotacje.csv` | statystyki pliku i tabela odcinków |
| `wyniki/wynik_resnet50_N1.mp4`, `wyniki/wynik_mobilenet_v3_large_N1.mp4` | filmy wynikowe z etykietami (pełny przebieg, N = 1) |
| `wyniki/predykcje_*_N{1,2,4,8}.csv` | predykcje dla każdej klatki: numer, czas, top-1…top-3, czy wywołano model |
| `wyniki/os_czasu_etykiety.csv` | wspólna oś czasu: referencja + oba modele |
| `wyniki/zgodnosc_odcinki.csv`, `wyniki/odcinki_kilka_i_przejscia.csv` | zgodność top-1 i analiza jakościowa |
| `wyniki/pomiary_przebiegow.csv`, `wyniki/przepustowosc.csv` | czasy wszystkich przebiegów i tabela przepustowości |
| `wyniki/opoznienie_etykiety.csv`, `wyniki/zgodnosc_wariantow_N.csv` | porównanie wariantów N |
| `wyniki/*.png` | wykresy użyte w sprawozdaniu |
| `wyniki/podsumowanie.md` | automatyczne podsumowanie liczb z notatnika |

Filmy dla wariantów N = 2, 4, 8 nie są dołączone, żeby nie powiększać repozytorium. Odtwarza je notatnik, a predykcje z tych wariantów są w plikach CSV. Plik źródłowy wideo nie jest dołączony (klip z serwisu YouTube).

## Uruchomienie

1. Otwórz notatnik w Google Colab (Środowisko wykonawcze → GPU).
2. Uruchom komórki po kolei. W sekcji 1 wgraj plik wideo, a w sekcji 2 wpisz odcinki (`SEGMENTS`) przed uruchomieniem modeli.
3. Wyniki trafią do katalogu `wyniki/` i paczki `wyniki_lab09.zip`.

Wymagania: `torch`, `torchvision`, `opencv-python-headless`, `pandas`, `matplotlib`.

---
Prowadzący: dr Tomasz Cieplak / mgr inż. Patryk Marek, Rok akademicki: 2026/27
