# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 9 — Klasyfikacja klatek nagrania gotowymi modelami (ResNet-50 vs MobileNetV3-Large)
**Autor / grupa:** _uzupełnij_
**Data:** 16.12.2026

## 1. Cel ćwiczenia

Celem było porównanie dwóch gotowych klasyfikatorów ImageNet-1K, **ResNet-50** i **MobileNetV3-Large**, na kolejnych klatkach filmu. Sprawdzałem:

- czy etykieta top-1 nałożona na film zgadza się z zawartością kadru (zgodność z adnotacją odcinków na osi czasu),
- czy cały potok (odczyt → preprocessing → inferencja → napis → zapis) nadąża za nominalnym FPS nagrania,
- jak inferencja co N klatek (N = 2, 4, 8) wpływa na przepustowość i na opóźnienie zmiany etykiety.

> **Zastrzeżenia dotyczące materiału (ważne dla interpretacji wyników):**
>
> 1. **Materiałem nie jest własne nagranie z zajęć.** Użyto pobranego klipu z YouTube Shorts („First Cup at the Desk ☕ Cozy Morning Coffee”, kanał SATOSHI). Klip ma 27,5 s (polecenie: 15–20 s), jest pionowy 720 × 1280 i ma 24 FPS. Scena: biurko przy oknie, kubek kawy, osoba otwierająca laptop i pisząca na klawiaturze. Plik źródłowy nie jest dołączony do repozytorium (prawa autorskie).
> 2. **Adnotacje odcinków nie opisują tego filmu.** Użyto przykładowego szablonu z notatnika: kubek 0–5 s, klawiatura 6,5–11,5 s, oba przedmioty 12,5–18 s. Klatki 18–27,5 s nie mają adnotacji.
>
> W efekcie **zgodność top-1 (rozdz. 3.2) nie mierzy samej trafności modeli**. Pomiary przepustowości (rozdz. 3.4) nie zależą od adnotacji.

## 2. Metoda i implementacja

### 2.1. Narzędzia i modele

| Element | Wartość |
|---|---|
| Środowisko | Google Colab, GPU **NVIDIA Tesla T4** (CUDA) |
| Biblioteki | PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, OpenCV 4.14.0, pandas, matplotlib |
| Model 1 | `resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)` |
| Model 2 | `mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2)` |
| Preprocessing | `weights.transforms()`: krótszy bok → 232 px, centralny wycinek 224 × 224, normalizacja ImageNet |
| Tryb inferencji | `model.eval()` + `torch.inference_mode()`, konwersja BGR → RGB przed transformacją |
| Zapis filmu | `cv2.VideoWriter`, kodek `mp4v`, rozdzielczość i FPS jak w wejściu |

Pełny kod: [`lab09_klasyfikacja_klatek.ipynb`](lab09_klasyfikacja_klatek.ipynb).

### 2.2. Najważniejsze fragmenty kodu

**Predykcja top-k dla klatki.** Model, transformacje i słownik klas pochodzą z jednego obiektu wag:

```python
def predict_topk(name, frame_bgr, k=3):
    m = MODELS[name]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    x = m["preprocess"](Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = m["model"](x)[0]
        scores, ids = logits.softmax(dim=0).topk(k)
    return [(m["categories"][i], s) for i, s in zip(ids.tolist(), scores.tolist())]
```

**Potok z inferencją co N klatek i pomiarem czasu.** Zegar obejmuje otwarcie pliku, dekodowanie, preprocessing, inferencję, napis oraz zapis i finalizację pliku. Każda klatka jest odczytywana i zapisywana. Między wywołaniami modelu nanoszona jest ostatnia predykcja.

```python
sync()                                   # torch.cuda.synchronize() na GPU
t0 = time.perf_counter()
cap = cv2.VideoCapture(VIDEO_PATH)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % N == 0:                       # klatka 0 zawsze dostaje predykcję
        top = predict_topk(model_name, frame, k=3)
        calls += 1
    draw_label(frame, model_name, N, top, i, inferred=(i % N == 0))
    writer.write(frame)                  # writer: ten sam FPS i rozdzielczość
    i += 1
cap.release(); writer.release()
sync()
elapsed = time.perf_counter() - t0       # przepustowość = i / elapsed
```

**Przypisanie klatki do odcinka.** Czas klatki to i / FPS, a przedziały są półotwarte `[początek, koniec)`:

```python
def segment_of(t):
    for k, (a, b, typ, classes) in enumerate(SEGMENTS):
        if a <= t < b:
            return k
    return None
```

### 2.3. Konfiguracja i dane

- **Przebieg:**
  1. adnotacja odcinków i walidacja nazw klas względem `weights.meta["categories"]`,
  2. pełny odczyt filmu i statystyki pliku,
  3. wczytanie wag i rozgrzewka (10 wywołań, poza pomiarem),
  4. pełny przebieg obu modeli przy N = 1 (CSV + film),
  5. warianty N = 2, 4, 8.
- **Pomiar czasu:** każdy wariant (model × N) uruchomiono 3 razy na tym samym pliku, urządzeniu i z tymi samymi ustawieniami kodowania. Raportowana jest mediana.
- **Metryka trafności:** odsetek klatek odcinka z jednym przedmiotem, w których top-1 = klasa docelowa. Top-3 obliczano pomocniczo, do wyjaśniania pomyłek.

**Statystyki filmu:**

| Parametr | Wartość |
|---|---|
| Kodek źródła | H.264 |
| Rozdzielczość | 720 × 1280 (pion) |
| Nominalny FPS | 24,0 |
| Liczba klatek wg metadanych | 660 |
| Liczba faktycznie odczytanych klatek | 660 |
| Długość = odczytane / FPS | 660 / 24 = **27,5 s** |
| Maks. odchylenie `CAP_PROP_POS_MSEC` od i/FPS | 0,0 ms (FPS stały) |

**Tabela odcinków (adnotacja użyta w przebiegu):**

| Odc. | Przedział [s] | Klatki | Liczba klatek | Typ | Klasy |
|---|---|---|---|---|---|
| 0 | [0,0; 5,0) | 0–119 | 120 | jeden przedmiot | coffee mug |
| 1 | [5,0; 6,5) | 120–155 | 36 | przejście | — |
| 2 | [6,5; 11,5) | 156–275 | 120 | jeden przedmiot | computer keyboard |
| 3 | [11,5; 12,5) | 276–299 | 24 | przejście | — |
| 4 | [12,5; 18,0) | 300–431 | 132 | kilka przedmiotów | coffee mug; computer keyboard |
| — | [18,0; 27,5) | 432–659 | 228 | bez adnotacji | — |

![Podgląd odcinków](wyniki/podglad_odcinkow.png)

## 3. Wyniki

### 3.1. Pliki z pełnego przebiegu (N = 1)

| Model | Film z etykietami | CSV (klatka, czas, top-1, top-3) |
|---|---|---|
| ResNet-50 | [`wyniki/wynik_resnet50_N1.mp4`](wyniki/wynik_resnet50_N1.mp4) | [`wyniki/predykcje_resnet50_N1.csv`](wyniki/predykcje_resnet50_N1.csv) |
| MobileNetV3-Large | [`wyniki/wynik_mobilenet_v3_large_N1.mp4`](wyniki/wynik_mobilenet_v3_large_N1.mp4) | [`wyniki/predykcje_mobilenet_v3_large_N1.csv`](wyniki/predykcje_mobilenet_v3_large_N1.csv) |

Oba filmy mają 660 klatek, 720 × 1280, 24 FPS. Wspólna oś czasu: [`wyniki/os_czasu_etykiety.csv`](wyniki/os_czasu_etykiety.csv).

### 3.2. Zgodność top-1 w odcinkach z jednym przedmiotem (N = 1)

| Odc. | Przedział [s] | Klasa docelowa | Model | Klatki | Trafienia top-1 | Top-1 | Trafienia top-3 | Top-3 |
|---|---|---|---|---|---|---|---|---|
| 0 | [0; 5) | coffee mug | ResNet-50 | 120 | 0 | 0,0% | 0 | 0,0% |
| 0 | [0; 5) | coffee mug | MobileNetV3-Large | 120 | 0 | 0,0% | 0 | 0,0% |
| 2 | [6,5; 11,5) | computer keyboard | ResNet-50 | 120 | 0 | 0,0% | 0 | 0,0% |
| 2 | [6,5; 11,5) | computer keyboard | MobileNetV3-Large | 120 | 0 | 0,0% | 0 | 0,0% |
| **razem** | | | ResNet-50 | 240 | 0 | **0,0%** | 0 | 0,0% |
| **razem** | | | MobileNetV3-Large | 240 | 0 | **0,0%** | 0 | 0,0% |

![Zgodność top-1](wyniki/zgodnosc_top1.png)

![Oś czasu etykiet](wyniki/os_czasu_etykiet.png)

**Rozkład top-1 w całym filmie (660 klatek):**

| Model | Najczęstsze top-1 | Średnie / mediana prawd. top-1 |
|---|---|---|
| ResNet-50 | window shade 317, notebook 204, mousetrap 77, cardigan 18, shoji 13 | 0,18 / 0,16 |
| MobileNetV3-Large | window shade 355, notebook 137, crossword puzzle 71, dining table 49, quill 37 | 0,32 / 0,33 |

**Klasy z adnotacji w rankingu top-3 (cały film):**

| Klasa w top-3 | ResNet-50 | MobileNetV3-Large |
|---|---|---|
| `cup` | 72 klatki, 5,8–9,0 s | 0 |
| `coffee mug` | 52 klatki (41 w odc. 4) | 0 |
| `computer keyboard` | 95 klatek, 13,8–18,1 s (92 w odc. 4) | 43 klatki, 14,6–18,0 s |
| `laptop` | 109 klatek, 9,4–18,2 s | 124 klatki, 9,5–18,2 s |

### 3.3. Odcinek z kilkoma przedmiotami i przejścia

| Odc. | Typ | Model | Klatki | Top-1 z klas w kadrze | Zmiany etykiety | Najczęstsze top-1 |
|---|---|---|---|---|---|---|
| 1 | przejście | ResNet-50 | 36 | 0 | 5 | cardigan 18, mousetrap 14, potter's wheel 4 |
| 1 | przejście | MobileNetV3-Large | 36 | 0 | 0 | crossword puzzle 36 |
| 3 | przejście | ResNet-50 | 24 | 0 | 0 | notebook 24 |
| 3 | przejście | MobileNetV3-Large | 24 | 0 | 0 | window shade 24 |
| 4 | kilka | ResNet-50 | 132 | 0 | 6 | notebook 124, window screen 5, pajama 2 |
| 4 | kilka | MobileNetV3-Large | 132 | 0 | 9 | notebook 115, window shade 9, crossword puzzle 4 |

![Odcinek z kilkoma przedmiotami](wyniki/odcinek_kilka_4.png)

### 3.4. Przepustowość potoku

Warunki: ten sam plik (660 klatek, 720 × 1280), Tesla T4, kodek `mp4v`, pomiar po rozgrzewce, mediana z 3 przebiegów. **Próg = nominalny FPS nagrania = 24,0 kl./s.**

| Model | N | Odczytane klatki | Wywołania modelu | Czas (mediana) [s] | Przepustowość (mediana) [kl./s] | Min–max [kl./s] | Aktualizacje etykiety [1/s] | ≥ 24 kl./s |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 1 | 660 | 660 | 19,11 | **34,5** | 33,0–34,8 | 24,0 | tak |
| ResNet-50 | 2 | 660 | 330 | 14,70 | 44,9 | 40,6–50,3 | 12,0 | tak |
| ResNet-50 | 4 | 660 | 165 | 10,27 | 64,2 | 62,2–64,5 | 6,0 | tak |
| ResNet-50 | 8 | 660 | 83 | 8,83 | 74,7 | 57,7–87,3 | 3,0 | tak |
| MobileNetV3-Large | 1 | 660 | 660 | 17,55 | **37,6** | 35,7–38,1 | 24,0 | tak |
| MobileNetV3-Large | 2 | 660 | 330 | 12,66 | 52,1 | 37,5–52,6 | 12,0 | tak |
| MobileNetV3-Large | 4 | 660 | 165 | 9,99 | 66,1 | 56,9–75,4 | 6,0 | tak |
| MobileNetV3-Large | 8 | 660 | 83 | 8,78 | 75,1 | 56,8–77,2 | 3,0 | tak |

**Najmniejsze sprawdzone N, przy którym potok osiąga nominalne 24 FPS: ResNet-50 — N = 1, MobileNetV3-Large — N = 1.**

![Przepustowość](wyniki/przepustowosc.png)

### 3.5. Opóźnienie etykiety przy inferencji co N klatek

Klasa z adnotacji (`computer keyboard`) nie wystąpiła jako top-1 w żadnym wariancie, więc automatyczna analiza w notatniku dała wynik pusty. Opóźnienie zmierzono na rzeczywistych zmianach etykiety przy N = 1: brano pierwszą klatkę, w której wariant N pokazuje nową etykietę.

| Zmiana etykiety (zmiana ujęcia) | Model | N = 1 | N = 2 | N = 4 | N = 8 |
|---|---|---|---|---|---|
| → `notebook` (otwieranie laptopa, ok. 9,4 s) | ResNet-50 | kl. 226 | 226 (+0) | 228 (+2 kl. = 83 ms) | 232 (+6 kl. = 250 ms) |
| → `notebook` (ok. 10,4 s) | MobileNetV3-Large | kl. 249 | 250 (+1 = 42 ms) | 252 (+3 = 125 ms) | 256 (+7 = 292 ms) |
| → `window shade` (powrót kadru z oknem, ok. 18,3 s) | ResNet-50 | kl. 441 | 442 (+1 = 42 ms) | 444 (+3 = 125 ms) | 448 (+7 = 292 ms) |
| → `window shade` (ok. 18,3 s) | MobileNetV3-Large | kl. 440 | 440 (+0) | 440 (+0) | 440 (+0) |

Klatki, w których etykieta wariantu N różni się od N = 1 (cały film, 660 klatek):

| Model | N = 2 | N = 4 | N = 8 |
|---|---|---|---|
| ResNet-50 | 19 (2,9%) | 46 (7,0%) | 61 (9,2%) |
| MobileNetV3-Large | 23 (3,5%) | 62 (9,4%) | 93 (14,1%) |

![Etykiety wokół zmiany ujęcia](wyniki/opoznienie_etykiety.png)

### 3.6. Porównanie z baseline

Jako punkt odniesienia przyjęto **wariant N = 1** (inferencja na każdej klatce) oraz wyniki z materiałów do zajęć (CPU Apple M4 Pro, 30,3 FPS):

| | Materiały do zajęć (CPU M4 Pro) | Ten pomiar (GPU T4) |
|---|---|---|
| ResNet-50, N = 1 | 41,3 kl./s, próg spełniony przy N = 1 | 34,5 kl./s, próg spełniony przy N = 1 |
| MobileNetV3-Large | próg spełniony dopiero przy N = 4 | 37,6 kl./s, próg spełniony przy N = 1 |
| Próg | 30,3 kl./s | 24,0 kl./s |

Wyniki nie są bezpośrednio porównywalne: inne urządzenie, rozdzielczość, FPS i plik. Kierunek wniosku jest jednak zgodny: ResNet-50 nadąża bez rzadszej inferencji. W tym pomiarze MobileNetV3-Large również.

## 4. Analiza i interpretacja

### 4.1. Co faktycznie widać w klipie i dlaczego zgodność wynosi 0%

Rzeczywisty przebieg klipu:

| Czas | Co widać w kadrze |
|---|---|
| ok. 0–5 s | Szeroki kadr biurka przy oknie. Mały kubek stoi przy prawej dolnej krawędzi. |
| ok. 5–9 s | Osoba sięga po kubek. |
| ok. 9,5–13,5 s | Otwieranie laptopa. |
| ok. 13,5–18 s | Dłonie na klawiaturze laptopa, kubek w tle. |
| ok. 18–27,5 s | Ponownie kadr z oknem. |

Odcinek oznaczony jako `computer keyboard` (6,5–11,5 s) pokazuje więc głównie sięganie po kubek i otwieranie laptopa. Wynik 0/240 wynika przede wszystkim z niezgodności adnotacji z treścią kadru.

Ranking top-3 pokazuje, że modele „widzą” przedmioty, gdy są one wyraźnie w kadrze:
- ResNet-50 ma `cup` w top-3 dokładnie w czasie sięgania po kubek (5,8–9,0 s),
- `computer keyboard` pojawia się w top-3 podczas pisania (ResNet-50: 92 ze 132 klatek odc. 4).

Na pierwszym miejscu wygrywa jednak obiekt zajmujący największą część wycinka.

### 4.2. Przypadki błędne

![Wybrane pomyłki](wyniki/pomylki.png)

Żółta ramka to centralny wycinek podawany do modelu. Przy pionowym kadrze 720 × 1280 ma on bok ok. 695 px, czyli obejmuje środkowe ~54% wysokości obrazu.

| Klatka (czas) | Model | Ranking top-3 | Prawdopodobna przyczyna |
|---|---|---|---|
| 60 (2,50 s) | ResNet-50 | window shade 13,9%, dining table 9,1%, desk 3,4% | Kubek leży poza wycinkiem. Model opisuje tło (firanka, blat). |
| 33 (1,38 s) / 91 (3,79 s) | MobileNetV3-Large | window shade 34,8% / dining table 30,0% | Jak wyżej. Etykieta przechodzi między „firanką” a „stołem” przy drobnych zmianach światła. |
| 187 (7,79 s) | ResNet-50 | mousetrap 5,4%, cup 3,7%, cardigan 3,5% | Kubek przysłonięty dłonią, obok rękaw swetra i drewniany blat. Rozkład jest płaski, a `cup` zajmuje 2. miejsce z niemal tym samym wynikiem. |
| 250 (10,42 s) | ResNet-50 | notebook 32,8%, laptop 15,1%, window screen 2,6% | Kadr pokazuje otwierany laptop. Klasa `notebook` (notebook komputerowy) **opisuje kadr poprawnie**, a błąd wynika z adnotacji. |
| 235 (9,79 s) | MobileNetV3-Large | window shade 37,7%, notebook 9,8%, shoji 3,4% | Laptop jest w dolnej części wycinka, a większość pola zajmuje jasne okno. |

Najdłuższe ciągi błędów:
- **ResNet-50:** klatki 11–110 (`window shade`), 156–218 (`mousetrap`), 226–275 (`notebook`).
- **MobileNetV3-Large:** klatki 5–62 (`window shade`), 73–109 (`dining table`), 223–248 (`window shade`).

Są to długie, stabilne serie, a nie pojedyncze skoki, czyli błąd systematyczny (skład kadru i adnotacja), a nie szum.

Niskie prawdopodobieństwa top-1 (średnio 0,18 dla ResNet-50 i 0,32 dla MobileNetV3-Large) pokazują, że w scenie nie ma jednego dominującego obiektu.

**Ujęcie z kilkoma przedmiotami (odc. 4):** oba modele niemal cały czas wskazują `notebook` (124/132 i 115/132 klatek). Wybierają obiekt największy i centralny, a nie fragment (klawiaturę) ani mały kubek z boku. Etykieta klasyfikatora dotyczy całej klatki i nie mówi, ile obiektów jest w kadrze ani gdzie. Do tego potrzebna jest detekcja.

**Przejścia:** w przejściu 1 ResNet-50 zmienia etykietę 5 razy (cardigan → mousetrap → potter's wheel), a MobileNetV3-Large stabilnie wskazuje `crossword puzzle`. Etykiety opisują fakturę (sweter, drewno), a nie przedmiot.

### 4.3. Interpretacja pomiarów czasu

- **Zapas względem kamery:** przy N = 1 oba modele przekraczają 24 FPS: ResNet-50 o ok. 44%, MobileNetV3-Large o ok. 57%.
- **Mała różnica między modelami** (ok. 9%), choć MobileNetV3-Large ma wielokrotnie mniej obliczeń. Z różnicy czasów N = 1 i N = 8 (577 wywołań mniej) wynika koszt jednego wywołania: **ok. 17,8 ms (ResNet-50) i 15,2 ms (MobileNetV3-Large)**. Składa się na niego konwersja i skalowanie klatki 720 × 1280 w PIL na CPU, transfer do GPU i `forward`. Na GPU dominuje preprocessing na CPU, a nie sieć.
- **Nasycenie przy dużym N:** przejście z N = 4 na N = 8 daje już tylko +16% (ResNet-50) i +14% (MobileNetV3-Large). Potok zbliża się do limitu dekodowania i kodowania wideo, szacunkowo ok. 85–90 kl./s.
- **Rozrzut pomiarów:** pierwsze powtórzenia niektórych wariantów były wolniejsze (np. MobileNetV3-Large N = 2: 37,5 vs 52,1–52,6 kl./s), więc raportowana jest mediana. Rozrzut wynika ze współdzielonego środowiska Colab.
- **Opóźnienie etykiety:** przy rzadszej inferencji etykieta reaguje później o 0 do N−1 klatek, czyli przy 24 FPS maksymalnie o ok. 42 ms (N = 2), 125 ms (N = 4) i 292 ms (N = 8). Zmierzone wartości mieszczą się dokładnie w tych granicach. Zero występuje, gdy zmiana przypada na klatkę z wywołaniem modelu (kl. 440 jest podzielna przez 8).
- **Wygładzanie:** rzadsza inferencja usuwa jednoklatkowe skoki etykiety. Przykład: ResNet-50, klatka 111 (`shower curtain`) przy N = 1 znika przy N = 4 i N = 8. Stąd rośnie odsetek różnic względem N = 1, który jest większy dla MobileNetV3-Large, bo jego etykiety częściej się zmieniają.

### 4.4. Ograniczenia

- Pobrany klip zamiast własnego nagrania z zajęć, dłuższy od wymaganych 15–20 s.
- Adnotacja niezgodna z treścią filmu, a 228 klatek nie ma żadnej adnotacji.
- Pionowy kadr sprawia, że centralny wycinek odcina ok. 46% wysokości obrazu.
- Pomiar czasu dotyczy pliku na współdzielonym GPU. Praca na żywo dodałaby przechwytywanie obrazu i buforowanie.

## 5. Wnioski

1. **Oba potoki nadążają za nagraniem już przy inferencji na każdej klatce.** Na GPU Tesla T4, dla filmu 720 × 1280 przy 24 FPS: ResNet-50 osiąga 34,5 kl./s, a MobileNetV3-Large 37,6 kl./s. Najmniejsze sprawdzone N spełniające próg to **N = 1** dla obu modeli.
2. **Na GPU lżejszy model daje niewielki zysk** (ok. 9%), bo czas potoku zdominowany jest przez przetwarzanie pełnej klatki na CPU oraz dekodowanie i zapis wideo. Zwiększanie N powyżej 4 przynosi coraz mniejszy zysk.
3. **Inferencja co N klatek opóźnia reakcję etykiety maksymalnie o (N−1)/FPS** (do ok. 292 ms przy N = 8) i jednocześnie tłumi krótkie skoki etykiety.
4. **Zgodność top-1 = 0% nie świadczy o jakości modeli.** Wynika z niezgodnej adnotacji i niekorzystnego składu kadru: mały kubek na skraju pionowego obrazu, dominujące okno, ostre światło. Ranking top-3 pokazuje, że gdy przedmioty są wyraźnie widoczne, modele je rozpoznają (`cup`, `coffee mug`, `computer keyboard`). Na pierwszym miejscu wygrywa jednak obiekt największy w centralnym wycinku.
5. **Kierunki poprawy:**
   - powtórzyć ćwiczenie na własnym nagraniu w poziomie (16:9), 720p, 30 FPS, z przedmiotem z bliska w środku kadru i na neutralnym tle,
   - adnotację wykonać po obejrzeniu filmu, a przed uruchomieniem modeli,
   - aby przyspieszyć potok, skalować klatkę w OpenCV przed konwersją do PIL albo wykonywać preprocessing na GPU,
   - dla scen z kilkoma przedmiotami użyć detekcji zamiast klasyfikacji całej klatki.

---

Prowadzący: dr Tomasz Cieplak / mgr inż. Patryk Marek, Rok akademicki: 2026/27
