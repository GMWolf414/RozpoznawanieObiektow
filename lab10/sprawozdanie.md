# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 10 — Transfer learning: własny rozpoznawacz obiektów
**Autor / grupa:** _uzupełnij_
**Data:** 16.12.2026

## 1. Cel ćwiczenia

Celem było zbudowanie klasyfikatora zdjęć metodą transfer learningu i porównanie dwóch strategii na tych samych danych:

- **ekstrakcja cech:** zamrożony, pretrenowany backbone; uczona jest wyłącznie nowa głowica,
- **fine-tuning:** od pierwszej epoki uczony jest cały model (backbone i głowica) z małym współczynnikiem uczenia.

Dla obu strategii porównano trafność walidacyjną i testową, czas treningu, liczbę uczonych parametrów, krzywe uczenia i pomyłki. Wykonano też wszystkie trzy rozszerzenia nieobowiązkowe:
- drugą architekturę (EfficientNet-B0),
- krótki fine-tuning po wytrenowaniu głowicy,
- własną sieć uczoną od zera.

## 2. Metoda i implementacja

### 2.1. Dane

**Źródło:** zbiór [Healthy and Bleached Corals Image Classification](https://www.kaggle.com/datasets/vencerlanz09/healthy-and-bleached-corals-image-classification) (Kaggle, autor: vencerlanz09), pobrany w notatniku przez `kagglehub`. Zdjęcia są w dwóch katalogach, a nazwa katalogu jest etykietą klasy:

| Indeks | Klasa | Opis |
|---|---|---|
| 0 | `bleached_corals` | koralowce wybielone (utrata symbiotycznych glonów, biały lub jasny szkielet) |
| 1 | `healthy_corals` | koralowce zdrowe |

![Przykłady klas](wyniki/przyklady_klas.png)

**Kontrola duplikatów.** Dla każdego zdjęcia policzono skrót percepcyjny dHash 16 × 16 (256 bitów). Zdjęcia, których skróty różnią się o co najwyżej 12 bitów, połączono w grupy. Znaleziono **19 grup niemal identycznych zdjęć (41 zdjęć)**. Każda grupa w całości trafiła do jednej części podziału.

**Sprzeczne etykiety w zbiorze źródłowym.** Kontrola duplikatów ujawniła, że **9 zdjęć występuje jednocześnie w katalogu `bleached_corals` i `healthy_corals`** (ten sam plik, ta sama nazwa). Każda taka para trafiła w całości do jednej części podziału: 7 par do treningu, 1 do walidacji, 1 do testu. Para w zbiorze testowym gwarantuje jeden błąd każdego modelu, czyli górną granicę trafności testowej 122/123 = 99,2%. Pary w treningu podają modelowi sprzeczne sygnały. Pliki zostawiono bez zmian, aby nie modyfikować zbioru źródłowego. Ich listę można odtworzyć z [`wyniki/podzial_danych.csv`](wyniki/podzial_danych.csv).

![Grupy duplikatów](wyniki/grupy_duplikatow.png)

**Podział danych** wykonano przed augmentacją. Był warstwowany względem klas, w proporcjach 70 / 15 / 15, z ziarnem 42. Pełna lista przypisań: [`wyniki/podzial_danych.csv`](wyniki/podzial_danych.csv).

| Klasa | Train | Val | Test | Razem |
|---|---|---|---|---|
| bleached_corals | 339 | 73 | 73 | 485 |
| healthy_corals | 320 | 68 | 50 | 438 |
| **Razem** | **659** | **141** | **123** | **923** |

Proporcje klas są zbliżone we wszystkich częściach: w zbiorze testowym klasa `healthy` stanowi 41%, w treningowym 49%. Zbiór testowy jest nieco mniejszy od walidacyjnego, bo całe grupy duplikatów trafiały do jednej części.

### 2.2. Narzędzia i modele

| Element | Wartość |
|---|---|
| Środowisko | Google Colab, GPU **NVIDIA Tesla T4** |
| Biblioteki | PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, pandas, matplotlib |
| Model główny | ResNet-18, wagi `ResNet18_Weights.IMAGENET1K_V1`, nowa głowica `Linear(512, 2)` |
| Model dodatkowy | EfficientNet-B0, wagi `EfficientNet_B0_Weights.IMAGENET1K_V1`, nowa głowica `Linear(1280, 2)` |
| Własna sieć | SmallCNN: 5 bloków Conv3×3–BN–ReLU–MaxPool (32→64→128→256→256 kanałów), GAP, Dropout 0,3, `Linear(256, 2)` |
| Transformacje (trening) | `RandomResizedCrop(224)`, `RandomHorizontalFlip`, normalizacja ImageNet |
| Transformacje (val/test) | `Resize(256)`, `CenterCrop(224)`, normalizacja ImageNet |

Pełny kod: [`lab10_transfer_learning.ipynb`](lab10_transfer_learning.ipynb).

### 2.3. Najważniejsze fragmenty kodu

**Wspólny punkt startu.** Model bazowy z nową głowicą tworzony jest raz, a oba warianty są jego kopiami. Identyczność wag, łącznie z głowicą i statystykami BatchNorm, sprawdza asercja.

```python
base_r18 = build_pretrained("ResNet-18", N_CLASSES)        # ImageNet + nowa głowica
fe_r18 = configure(copy.deepcopy(base_r18), "ResNet-18", "fe")
ft_r18 = configure(copy.deepcopy(base_r18), "ResNet-18", "ft")
assert all(torch.equal(a, b) for a, b in
           zip(fe_r18.state_dict().values(), ft_r18.state_dict().values()))
```

**Zamrażanie.** W ekstrakcji cech najpierw zamrażany jest cały model, a potem odmrażana głowica. W każdej epoce ekstraktor pracuje w trybie `eval()`, więc nie zmieniają się też statystyki BatchNorm (zgodnie ze wstępem teoretycznym).

```python
def configure(model, arch, mode):
    if mode == "fe":
        model.requires_grad_(False)
        get_head(model, head_name).requires_grad_(True)
    else:
        model.requires_grad_(True)
    return model.to(device)

# w pętli epok, wariant "fe":
model.eval()
get_head(model, ARCHS[arch][2]).train()
```

**Optymalizator tylko na uczonych parametrach i wybór wag po walidacji.** Wybierana jest pierwsza epoka z najwyższą trafnością walidacyjną. Kopia wag powstaje przez `deepcopy`, a model testowy wczytuje ją przez `load_state_dict`.

```python
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.Adam(params, lr=lr)
assert sum(len(g["params"]) for g in opt.param_groups) == len(params) > 0
...
if val_acc > best_acc:
    best_acc, best_epoch = val_acc, epoch
    best_state = copy.deepcopy(model.state_dict())
...
model.load_state_dict(res["best_state"])
test_acc, _, preds, probs = evaluate(model, test_dl)
```

**Krótki fine-tuning po treningu głowicy.** Wczytywane są wagi wybrane po ekstrakcji cech, sieć jest odmrażana i powstaje nowy optymalizator obejmujący wszystkie parametry.

```python
staged.load_state_dict(RESULTS["R18 ekstrakcja cech"]["best_state"])
staged = configure(staged, "ResNet-18", "ft")
res = train(staged, "ft", LR_FT, STAGED_EPOCHS, "R18 głowica → fine-tuning")
```

### 2.4. Konfiguracja

| Parametr | Wartość |
|---|---|
| Optymalizator / funkcja straty | Adam / `CrossEntropyLoss` |
| LR: ekstrakcja cech / fine-tuning / sieć od zera | 1e-3 / 1e-4 / 1e-3 |
| Epoki | 10 (krótki fine-tuning: +4) |
| Wielkość partii | 32 |
| Ziarno | 42 (te same podział, kolejność partii i augmentacje w każdym wariancie) |
| Wybór wag | pierwsza epoka z najwyższą trafnością walidacyjną |
| Czas treningu | wszystkie epoki łącznie z walidacją po każdej epoce |
| Trafność treningowa | liczona na bieżąco na augmentowanych partiach w trybie treningowym |

## 3. Wyniki

### 3.1. Porównanie wariantów obowiązkowych (ResNet-18)

| Wariant | Uczone parametry | Wybrana epoka | Val acc | **Test acc** | Błędy (test) | Czas treningu |
|---|---|---|---|---|---|---|
| Ekstrakcja cech | **1 026** | 8 | 82,98% | **67,48%** | 40 / 123 | 25,9 s |
| Fine-tuning | 11 177 538 | 7 | 85,11% | **72,36%** | 34 / 123 | 26,7 s |

**Trafność testowa w klasach:**

| Klasa | Zdjęcia (test) | Ekstrakcja cech: błędy | Ekstrakcja cech: acc | Fine-tuning: błędy | Fine-tuning: acc |
|---|---|---|---|---|---|
| bleached_corals | 73 | 30 | 58,9% | 33 | 54,8% |
| healthy_corals | 50 | 10 | 80,0% | 1 | 98,0% |

**Część wspólna pomyłek testowych:** 25 zdjęć jest błędnie klasyfikowanych przez oba modele, 15 tylko przez ekstrakcję cech, 9 tylko przez fine-tuning.

### 3.2. Krzywe uczenia

![Krzywe uczenia ResNet-18](wyniki/krzywe_uczenia.png)

| Epoka | EC: train acc | EC: val acc | FT: train acc | FT: val acc | FT: val loss |
|---|---|---|---|---|---|
| 1 | 54,6% | 65,2% | 69,0% | 81,6% | 0,368 |
| 2 | 68,1% | 78,0% | 81,3% | 83,0% | 0,355 |
| 4 | 72,2% | 76,6% | 87,0% | 77,3% | 0,408 |
| 7 | 77,5% | 79,4% | 92,3% | **85,1%** | 0,522 |
| 8 | 78,8% | **83,0%** | 91,5% | 82,3% | 0,521 |
| 9 | 80,0% | 81,6% | 91,4% | 73,0% | 0,710 |
| 10 | 79,8% | 79,4% | 92,0% | 84,4% | 0,499 |

Pełna historia wszystkich epok: [`wyniki/historia_treningu.csv`](wyniki/historia_treningu.csv).

### 3.3. Predykcje obu modeli na tych samych zdjęciach testowych

Najpierw pokazane są zdjęcia z pomyłką co najmniej jednego modelu, potem przykłady poprawne. EC = ekstrakcja cech, FT = fine-tuning, ✗ = błąd, w nawiasie pewność (softmax).

![Predykcje testowe](wyniki/predykcje_test.png)

Pełna lista 49 zdjęć testowych z pomyłką co najmniej jednego modelu: [`wyniki/pomylki_test.csv`](wyniki/pomylki_test.csv).

### 3.4. Rozszerzenia: wspólna tabela

Wszystkie warianty korzystają z tego samego podziału danych, wielkości partii i urządzenia. W ostatniej kolumnie podano 95% przedział ufności Wilsona dla trafności testowej (n = 123).

| Wariant | Architektura | Strategia | Uczone parametry | Wybrana epoka | Val acc | **Test acc** | Czas | 95% CI (test) |
|---|---|---|---|---|---|---|---|---|
| R18 ekstrakcja cech | ResNet-18 | zamrożony backbone, 10 ep. | 1 026 | 8 | 82,98% | 67,48% | 25,9 s | 58,8–75,1% |
| R18 fine-tuning | ResNet-18 | cała sieć, 10 ep. | 11 177 538 | 7 | 85,11% | 72,36% | 26,7 s | 63,9–79,5% |
| EffB0 ekstrakcja cech | EfficientNet-B0 | zamrożony backbone, 10 ep. | 2 562 | 10 | 85,11% | 75,61% | 21,8 s | 67,3–82,3% |
| EffB0 fine-tuning | EfficientNet-B0 | cała sieć, 10 ep. | 4 010 110 | 7 | **90,07%** | 74,80% | 39,5 s | 66,5–81,6% |
| R18 głowica → fine-tuning | ResNet-18 | głowica 8 ep. (z EC) + cała sieć 4 ep. | 11 177 538 | 3 | 84,40% | **77,24%** | 12,8 s (+25,9 s) | 69,1–83,8% |
| Własna CNN od zera | SmallCNN | losowe wagi, 10 ep. | 979 746 | 9 | 81,56% | 65,04% | 25,2 s | 56,3–72,9% |

![Porównanie wariantów](wyniki/porownanie_wariantow.png)

![Krzywe uczenia rozszerzeń](wyniki/krzywe_uczenia_rozszerzenia.png)

**Krótki fine-tuning po treningu głowicy** (ten sam model przed i po dodatkowym etapie):

| | Przed (wagi po ekstrakcji cech) | Po 4 epokach fine-tuningu | Zmiana |
|---|---|---|---|
| Trafność testowa | 67,48% | 77,24% | **+9,76 p.p.** (12 zdjęć) |
| Trafność walidacyjna | 82,98% | 84,40% | +1,42 p.p. |
| Czas | 25,9 s | +12,8 s | łącznie 38,7 s |

### 3.5. Porównanie z baseline

Jako baseline przyjęto **ekstrakcję cech na ResNet-18**, czyli najprostszy wariant transfer learningu, w którym uczy się tylko 1 026 parametrów. Względem niego:
- fine-tuning daje **+4,88 p.p.** na teście przy +0,8 s czasu,
- EfficientNet-B0 z ekstrakcją cech daje +8,13 p.p. i jest o 4,1 s szybszy,
- wariant etapowy daje **+9,76 p.p.**,
- sieć uczona od zera daje −2,44 p.p.

Klasyfikator zawsze wskazujący klasę większościową (`bleached_corals`) osiągnąłby na teście 73/123 = **59,3%**. Wszystkie warianty go przewyższają.

## 4. Analiza i interpretacja

### 4.1. Która strategia była lepsza na tych danych?

- **Trafność testowa:** fine-tuning osiągnął 72,36% wobec 67,48% dla ekstrakcji cech, czyli 6 błędów mniej. Różnica nie jest jednak istotna statystycznie. Test McNemara na zdjęciach, na których modele się różnią (15 vs 9), daje p = 0,31, a przedziały ufności mocno się nakładają. Przy 123 zdjęciach testowych jedno zdjęcie to 0,81 p.p.
- **Czas:** praktycznie identyczny (25,9 s vs 26,7 s). Ekstrakcja cech aktualizuje 1 026 parametrów zamiast 11,2 mln, ale i tak musi wykonać pełne przejście w przód przez ResNet-18. Przy małych obrazach i 659 zdjęciach czas epoki (ok. 2–2,5 s) dominuje wczytywanie danych i augmentacja na CPU, a nie wsteczna propagacja na GPU. Różnica kosztu ujawnia się dopiero przy cięższym modelu: EfficientNet-B0 trenował się 21,8 s przy ekstrakcji cech i 39,5 s przy fine-tuningu.
- **Krzywe uczenia** pokazują różny charakter obu strategii:
  - *Ekstrakcja cech* uczy się powoli i stabilnie. Trafność treningowa rośnie do ok. 80% i jest niższa od walidacyjnej, bo jest liczona na mocno augmentowanych wycinkach `RandomResizedCrop`. Model nie przeucza się, ale ma za mało swobody, by w pełni rozdzielić klasy na gotowych cechach ImageNet.
  - *Fine-tuning* już po 1 epoce osiąga 81,6% na walidacji. Trafność treningowa dochodzi do 92%, a strata walidacyjna rośnie od 2. epoki (0,355 → 0,710 w 9. epoce), przy silnych wahaniach trafności walidacyjnej (73–85%). To typowe objawy **przeuczenia**: model dopasowuje się do szczegółów zbioru treningowego.

### 4.2. Analiza pomyłek

- **Asymetria klas.** Oba modele mylą się głównie na koralowcach wybielonych, które klasyfikują jako zdrowe: ekstrakcja cech w 30 z 73 przypadków, fine-tuning w 33 z 73. Fine-tuning prawie bezbłędnie rozpoznaje zdrowe koralowce (98%), ale kosztem silnego **przesunięcia w stronę klasy `healthy`**. Jego błędne predykcje mają często bardzo wysoką pewność (0,95–1,00), więc model jest źle skalibrowany. Ekstrakcja cech myli się bardziej „ostrożnie” (pewność zwykle 0,55–0,75) i równomierniej w obu klasach.
- **Pomyłki wspólne (25 zdjęć)** dotyczą przypadków trudnych z natury. Widać to na zdjęciach w rozdz. 3.3:
  1. **Szerokie ujęcia rafy z częściowym wybieleniem.** Kilka białych kolonii zajmuje mały fragment kadru wśród brązowych i zielonych koralowców. Etykieta całego zdjęcia brzmi `bleached`, ale większość pikseli wygląda jak zdrowa rafa. To ten sam problem co w lab09: jedna etykieta dla całego obrazu.
  2. **Wątpliwe i sprzeczne etykiety.** Niektóre zdjęcia oznaczone jako `bleached` przedstawiają intensywnie kolorowe, brązowe, żółte lub pomarańczowe struktury (np. zdjęcie z nurkiem i pomarańczową gorgonią, mózgowiec o żółtym wzorze). Wybielenie nie jest tu oczywiste nawet dla człowieka. Szum w etykietach potwierdza 9 zdjęć zapisanych w zbiorze jednocześnie w obu klasach (rozdz. 2.1); jedna z tych par jest w teście i daje pomyłkę niezależnie od modelu.
  3. **Kolor wody i oświetlenie.** Turkusowe tło i niebieska dominanta dominują nad kolorem samego koralowca.
- **Pomyłki naprawione przez fine-tuning (15 zdjęć):** 10 to zdrowe koralowce, które ekstrakcja cech uznała za wybielone, a 5 to koralowce wybielone. Ekstrakcja cech myliła się na nich z niską pewnością (0,52–0,81, mediana 0,60). Fine-tuning usunął prawie wszystkie błędy w klasie `healthy` (z 10 do 1). Na pokazanym przykładzie wybielonego koralowca (biała kolonia w środku kadru wśród brązowych) fine-tuning ma 98% pewności, bo dostrojone cechy lepiej wychwytują wyraźną jasną teksturę szkieletu.
- **Pomyłki wprowadzone przez fine-tuning (9 zdjęć):** wybielone koralowce, które ekstrakcja cech rozpoznała z niską pewnością (0,51–0,88), a fine-tuning z wysoką pewnością uznał za zdrowe. To kolejny przejaw przesunięcia w stronę klasy `healthy`.

### 4.3. Różnica między trafnością walidacyjną a testową

Wszystkie warianty mają trafność testową o 7–15 p.p. niższą od walidacyjnej. Przyczyny:
1. **Optymistyczny wybór epoki:** wybieramy maksimum z 10 pomiarów na 141 zdjęciach walidacyjnych, co zawyża wynik walidacji, szczególnie przy dużych wahaniach (fine-tuning).
2. **Mały zbiór testowy** (123 zdjęcia, 95% CI ok. ±8 p.p.).
3. **Różnice trudności między częściami podziału:** w teście jest więcej wybielonych koralowców (59% wobec 52% w walidacji), czyli klasy, na której modele mylą się najczęściej.

Zbiór testowy nie był używany do żadnej decyzji, więc wyniki testowe są nieobciążoną oceną.

### 4.4. Rozszerzenia

- **Dwie architektury:**
  - EfficientNet-B0 wypadł lepiej od ResNet-18 przy obu strategiach: ekstrakcja cech 75,61% wobec 67,48%, fine-tuning 74,80% wobec 72,36%.
  - Przy ekstrakcji cech EfficientNet-B0 był też szybszy (21,8 s) i ma bogatszy wektor cech (1 280 wobec 512 wymiarów).
  - Fine-tuning EfficientNet-B0 dał najwyższą trafność walidacyjną (90,07%), ale nie przełożyło się to na test i trwał najdłużej (39,5 s).
  - Dla EfficientNet-B0 obie strategie dały podobny wynik testowy (różnica 0,8 p.p., 1 zdjęcie). Gotowe cechy tej sieci lepiej rozdzielają te klasy.
- **Krótki fine-tuning po treningu głowicy:** to najlepszy wariant w całym porównaniu.
  - Trafność testowa wzrosła z 67,48% do **77,24% (+9,76 p.p.)** kosztem 12,8 s dodatkowego treningu (łącznie 38,7 s).
  - Wytrenowana głowica sprawia, że dostrajanie backbone nie zaczyna od losowych błędów, więc cechy nie są „psute” na starcie.
  - Wybrana została już 3. epoka dostrajania, a w 4. epoce walidacja spadła. Kilka epok w zupełności wystarcza.
  - Wzrost na walidacji był mały (+1,4 p.p.), więc część zysku testowego może wynikać z losowości małego zbioru testowego.
- **Własna sieć od zera:** 65,04% na teście przy podobnym czasie (25,2 s). Wynik jest najsłabszy, choć tylko 2,4 p.p. poniżej ekstrakcji cech ResNet-18 (różnica w granicach błędu). Do 12,2 p.p. brakuje jej do najlepszego wariantu transfer learningu. Krzywe są nieregularne, a trafność treningowa nie przekracza 76%. Przy 659 zdjęciach sieć nie ma z czego nauczyć się dobrych cech i rozpoznaje głównie kolor i jasność.

### 4.5. Ograniczenia

- Mały zbiór testowy: różnice poniżej ok. 8 p.p. mieszczą się w niepewności pomiaru.
- Każdy wariant uruchomiono raz, z jednym ziarnem; nie uśredniano wyników z kilku powtórzeń.
- Strategie różnią się jednocześnie zakresem uczonych warstw i LR (zgodnie z poleceniem). Wynik mówi o całych konfiguracjach, a nie o samym zamrażaniu.
- Szum w etykietach zbioru: 9 zdjęć występuje w obu klasach, a część etykiet budzi wątpliwości. Do tego etykieta jest przypisana całemu zdjęciu przy częściowym wybieleniu.
- Czasy zmierzono na współdzielonym GPU w Colabie; obejmują wczytywanie danych i walidację.

## 5. Wnioski

1. **Na tych danych lepiej sprawdził się fine-tuning:**
   - trafność testowa 72,36% wobec 67,48% (+4,9 p.p., 6 błędów mniej),
   - praktycznie ten sam czas treningu (26,7 s wobec 25,9 s),
   - przewaga nie jest istotna statystycznie (McNemar p = 0,31),
   - fine-tuning przeucza się (rosnąca strata walidacyjna, wahania walidacji) i jest przesunięty w stronę klasy `healthy`: 98% trafności dla zdrowych, 55% dla wybielonych, często z bardzo wysoką pewnością.
2. **Ekstrakcja cech** jest stabilna i nie przeucza się. Uczy tylko 1 026 parametrów, ale gotowe cechy ImageNet ResNet-18 nie wystarczają do dobrego rozdzielenia koralowców wybielonych od zdrowych. Na małym zbiorze nie daje też oszczędności czasu, bo dominuje wczytywanie danych.
3. **Najlepszy wynik dało połączenie obu strategii:** najpierw głowica, potem 3–4 epoki fine-tuningu z LR 1e-4. Trafność testowa wyniosła 77,24% (+9,8 p.p. względem samej głowicy) przy dodatkowych 12,8 s. Lepszym punktem wyjścia była też architektura EfficientNet-B0 (ok. 75% przy obu strategiach).
4. **Transfer learning wyraźnie przewyższa sieć uczoną od zera.** Najlepsze warianty są o 10–12 p.p. lepsze przy tym samym budżecie epok.
5. **Główne źródła błędów:** częściowe wybielenie w szerokim kadrze, wątpliwe i sprzeczne etykiety (9 zdjęć w obu klasach) oraz dominanta koloru wody. Są to ograniczenia samej klasyfikacji całego obrazu.
6. **Kierunki poprawy:**
   - mocniejsza regularyzacja przy fine-tuningu (weight decay, wczesne zatrzymanie, mniejszy LR dla wczesnych warstw),
   - częściowe dostrajanie tylko `layer4`,
   - augmentacja kolorów (`ColorJitter`) ograniczająca wpływ dominanty wody,
   - ważenie klas lub dobór progu decyzji, aby zmniejszyć przesunięcie w stronę `healthy`,
   - kilka powtórzeń z różnymi ziarnami i większy zbiór testowy,
   - usunięcie 9 zdjęć ze sprzecznymi etykietami i przegląd etykiet zdjęć mylonych przez wszystkie modele.

---

Prowadzący: dr Tomasz Cieplak / mgr inż. Patryk Marek, Rok akademicki: 2026/27
