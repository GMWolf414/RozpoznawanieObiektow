# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów
**Zajęcia nr / temat:** 8 — ResNet: blok rezydualny i głębokie sieci
**Autor / grupa:** Oskar Pietrzak / Gl.03
**Data:** 08.12.2026

## 1. Cel ćwiczenia

Celem ćwiczenia było zbadanie, jak głębokość sieci splotowej i połączenia rezydualne wpływają na przebieg treningu oraz trafność klasyfikacji. Zaimplementowano blok `BasicBlock` (dwa sploty 3 × 3 z BatchNorm) w wariancie plain i rezydualnym, zbudowano cztery modele (dwie głębokości × dwa warianty), wytrenowano je w identycznym protokole na zbiorze FashionMNIST i porównano z `torchvision.models.resnet18`. W zakresie dodatkowym sprawdzono trzecią głębokość oraz normy gradientów w pierwszych warstwach.

## 2. Metoda i implementacja

**Narzędzia:** Python, PyTorch, torchvision, matplotlib. Kod: `lab08_resnet.ipynb`.

**Dane:** FashionMNIST (10 klas, obrazy 1 × 28 × 28). Zbiór treningowy (60 000) podzielono losowo ze stałym ziarnem na część treningową (54 000) i walidacyjną (6 000). Ten sam podział i ta sama kolejność paczek obowiązują dla wszystkich modeli. Zbiór testowy (10 000) użyto wyłącznie do końcowej oceny. Przygotowanie danych: `ToTensor` + normalizacja (średnia 0,2860, odchylenie 0,3530), bez augmentacji.

**Blok `BasicBlock`:** `Conv3×3(stride) → BN → ReLU → Conv3×3 → BN → [+ skrót] → ReLU`. W wariancie rezydualnym skrót jest tożsamościowy przy zgodnych kształtach, a przy zmianie liczby kanałów lub rozdzielczości jest projekcją `Conv1×1(stride, bez biasu) + BN`. W wariancie plain suma jest pomijana, a gałąź główna pozostaje identyczna.

```python
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, residual=True):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if residual and (stride != 1 or cin != cout):
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.short(x)
        return F.relu(out)
```

**Architektura `ResNetSmall`:** stem `Conv3×3(1→16) + BN + ReLU`, trzy etapy o 16, 32 i 64 kanałach (pierwszy blok etapów 2 i 3 ma krok 2: 16 × 28 × 28 → 32 × 14 × 14 → 64 × 7 × 7), następnie GAP → Flatten → Linear(64 → 10).

| Model | Bloki w etapach | Liczba bloków | Głębokość (1 + 2·bloki + 1) | Skróty |
|---|---|---|---|---|
| plain-6 | (2, 2, 2) | 6 | 14 | brak |
| res-6 | (2, 2, 2) | 6 | 14 | identity + 2 projekcje 1 × 1 |
| plain-12 | (4, 4, 4) | 12 | 26 | brak |
| res-12 | (4, 4, 4) | 12 | 26 | identity + 2 projekcje 1 × 1 |
| plain-18 / res-18 (dodatkowo) | (6, 6, 6) | 18 | 38 | jw. |

**Konfiguracja treningu (wspólna dla wszystkich modeli):** optymalizator Adam, lr = 1·10⁻³, rozmiar paczki 128, 10 epok, funkcja straty CrossEntropy, ziarno 0 (ta sama inicjalizacja generatora i kolejność paczek). W każdej epoce zapisywano średnią stratę treningową, trafność walidacyjną oraz średnią normę gradientu wag splotu stemu i pierwszego splotu pierwszego bloku.

## 3. Wyniki

### 3.1. Krzywe straty treningowej

![Strata treningowa](loss_curves.png)

**Strata treningowa w kolejnych epokach**

| Epoka | plain-6 | res-6 | plain-12 | res-12 |
|---:|---:|---:|---:|---:|
| 1 | 0,5541 | 0,4914 | 0,6513 | 0,4626 |
| 2 | 0,3011 | 0,2972 | 0,3598 | 0,2824 |
| 3 | 0,2555 | 0,2506 | 0,2999 | 0,2419 |
| 4 | 0,2261 | 0,2224 | 0,2658 | 0,2150 |
| 5 | 0,2054 | 0,2007 | 0,2452 | 0,1932 |
| 6 | 0,1880 | 0,1823 | 0,2250 | 0,1775 |
| 7 | 0,1786 | 0,1694 | 0,2167 | 0,1650 |
| 8 | 0,1652 | 0,1533 | 0,2035 | 0,1495 |
| 9 | 0,1534 | 0,1410 | 0,1943 | 0,1377 |
| 10 | 0,1413 | 0,1278 | 0,1847 | 0,1266 |

### 3.2. Trafność testowa

| Model | Bloki | Parametry | Strata tren. (ost. epoka) | Najl. trafność wal. | Trafność testowa |
|---|---|---:|---:|---:|---:|
| plain-6 | (2, 2, 2) | 172 218 | 0,1413 | 91,85% | 91,27% |
| res-6 | (2, 2, 2) | 174 970 | 0,1278 | 92,28% | 90,26% |
| plain-12 | (4, 4, 4) | 366 650 | 0,1847 | 92,40% | 91,38% |
| res-12 | (4, 4, 4) | 369 402 | 0,1266 | 92,30% | 91,74% |

### 3.3. Porównanie architektur z ResNet-18

| Model | Parametry | Liczba bloków (BasicBlock) | Głębokość | Docelowe wejście (C × H × W) | Wyjście |
|---|---:|---:|---:|---|---|
| plain-6 (2, 2, 2) | 172 218 | 6 | 14 | 1 × 28 × 28 | 10 klas |
| res-6 (2, 2, 2) | 174 970 | 6 | 14 | 1 × 28 × 28 | 10 klas |
| plain-12 (4, 4, 4) | 366 650 | 12 | 26 | 1 × 28 × 28 | 10 klas |
| res-12 (4, 4, 4) | 369 402 | 12 | 26 | 1 × 28 × 28 | 10 klas |
| torchvision ResNet-18 | 11 689 512 | 8 | 18 | 3 × 224 × 224 | 1000 klas |

Różnica 2 752 parametrów między wariantem rezydualnym a plain tej samej głębokości wynika wyłącznie z dwóch projekcji 1 × 1 z BN (16 → 32: 512 + 64; 32 → 64: 2 048 + 128). Skróty tożsamościowe nie mają parametrów, więc różnica nie zależy od liczby bloków. ResNet-18 ma mniej bloków niż modele (4, 4, 4), ale jest 32–68 razy większa od badanych modeli, bo pracuje na szerszych mapach (64–512 kanałów), ma stem 7 × 7 z max poolingiem i głowicę na 1000 klas.

### 3.4. Zakres dodatkowy

**Trzecia głębokość (6, 6, 6):**

| Bloki | Głębokość | Strata plain | Strata res | Różnica strat (plain − res) | Test plain | Test res | Różnica trafności (res − plain) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 (2, 2, 2) | 14 | 0,1413 | 0,1278 | 0,0135 | 91,27% | 90,26% | −1,01 pp |
| 12 (4, 4, 4) | 26 | 0,1847 | 0,1266 | 0,0581 | 91,38% | 91,74% | +0,36 pp |
| 18 (6, 6, 6) | 38 | 0,2310 | 0,1375 | 0,0935 | 90,54% | 92,19% | +1,65 pp |

**Normy gradientów w pierwszych warstwach:**

![Normy gradientów](grad_norms.png)

| Model | ‖∇W‖ stem, ep. 1 | ‖∇W‖ stem, ep. 10 | ‖∇W‖ blok 1, ep. 1 | ‖∇W‖ blok 1, ep. 10 |
|---|---:|---:|---:|---:|
| plain-6 | 0,5387 | 0,5735 | 0,8926 | 0,4418 |
| res-6 | 0,5207 | 0,6159 | 0,7869 | 0,4297 |
| plain-12 | 0,6032 | 0,5034 | 1,2433 | 0,3830 |
| res-12 | 0,6600 | 0,6753 | 0,9530 | 0,3658 |
| plain-18 | 0,7449 | 0,3875 | 1,8849 | 0,4434 |
| res-18 | 0,6213 | 0,5954 | 0,8479 | 0,3197 |

## 4. Analiza i interpretacja

Rodzina plain: zwiększenie głębokości z 6 do 12 bloków (14 → 26 warstw) zmieniło końcową stratę treningową z 0,1413 na 0,1847 (+30,7%), stratę po 1. epoce z 0,5541 na 0,6513, a trafność testową z 91,27% na 91,38%. Głębsza sieć plain gorzej dopasowała się do zbioru treningowego niż płytsza. Wyższa strata treningowa przy większej pojemności modelu to objaw degradacji, czyli trudności optymalizacji, a nie przeuczenia. Zmiana trafności testowej jest mniejsza niż 0,3 pp, czyli w granicach rozrzutu pojedynczego uruchomienia.

Rodzina rezydualna: zwiększenie głębokości z 6 do 12 bloków (14 → 26 warstw) zmieniło końcową stratę treningową z 0,1278 na 0,1266 (-1,0%), stratę po 1. epoce z 0,4914 na 0,4626, a trafność testową z 90,26% na 91,74%. Dodatkowe bloki obniżyły stratę treningową: dzięki skrótom większa głębokość przekłada się na lepsze dopasowanie, zgodnie z obserwacjami He i in.

6 bloków (14 warstw): strata końcowa plain 0,1413, rezydualna 0,1278; średnia strata ze wszystkich epok 0,2369 vs 0,2236; trafność testowa 91,27% vs 90,26% (-1,01 pp). Skróty przyspieszyły spadek straty i dały lepsze końcowe dopasowanie do danych treningowych.

12 bloków (26 warstw): strata końcowa plain 0,1847, rezydualna 0,1266; średnia strata ze wszystkich epok 0,2846 vs 0,2152; trafność testowa 91,38% vs 91,74% (+0,36 pp). Skróty przyspieszyły spadek straty i dały lepsze końcowe dopasowanie do danych treningowych.

18 bloków (38 warstw): strata końcowa plain 0,2310, rezydualna 0,1375; średnia strata ze wszystkich epok 0,3520 vs 0,2248; trafność testowa 90,54% vs 92,19% (+1,65 pp). Skróty przyspieszyły spadek straty i dały lepsze końcowe dopasowanie do danych treningowych.

Różnica strat końcowych plain − res w funkcji głębokości (6 bloków: 0,0135, 12 bloków: 0,0581, 18 bloków: 0,0935) rośnie wraz z liczbą bloków.

Gradienty w pierwszej warstwie: średnia norma gradientu wag stemu w 1. epoce — 6 bloków: 0,5387 (plain) vs 0,5207 (res); 12 bloków: 0,6032 (plain) vs 0,6600 (res); 18 bloków: 0,7449 (plain) vs 0,6213 (res). W najgłębszej parze (18 bloków) gradient w sieci plain jest większy niż w rezydualnej (stosunek plain/res = 1,20). Skrót tożsamościowy dodaje składnik g we wzorze ∇ₓL = g + J_F(x)ᵀg, który przenosi gradient do początkowych warstw z pominięciem splotów gałęzi głównej. Normy w sieciach plain pozostają niezerowe dzięki BatchNorm, co zgadza się z obserwacją He i in., że samo zanikanie gradientu nie tłumaczy degradacji.

Ograniczenia: każdy wariant trenowano jednokrotnie (jedno ziarno), więc różnice trafności testowej rzędu dziesiątych części punktu procentowego mieszczą się w typowym rozrzucie między uruchomieniami. Liczba epok (10) jest niewielka, a badane sieci są płytkie w porównaniu z eksperymentami He i in. (20–56 warstw na CIFAR-10), dlatego zjawisko degradacji może być słabiej widoczne niż w literaturze. FashionMNIST jest prostym zbiorem, na którym wszystkie modele osiągają wysoką trafność, co zmniejsza różnice między nimi.
## 5. Wnioski

1. W rodzinie plain zwiększenie głębokości z 6 do 12 bloków podniosło końcową stratę treningową (0,1413 → 0,1847), a trafność testowa zmieniła się z 91,27% na 91,38%.
2. W rodzinie rezydualnej zwiększenie głębokości obniżyło końcową stratę treningową (0,1278 → 0,1266), a trafność testowa zmieniła się z 90,26% na 91,74%.
3. Przy tej samej głębokości połączenia rezydualne dały niższą stratę treningową w 3 z 3 badanych głębokości (6, 12, 18), a różnica trafności testowej (res − plain) wyniosła od -1,01 pp do +1,65 pp. Różnice trafności sięgają ponad 0,5 pp, ale przy pojedynczym uruchomieniu należy je traktować ostrożnie.
4. Koszt skrótów jest pomijalny: 2 752 dodatkowych parametrów (dwie projekcje 1 × 1 z BN), niezależnie od liczby bloków; skróty tożsamościowe nie mają parametrów.
5. Wszystkie cztery modele są 32–68 razy mniejsze od ResNet-18 z TorchVision (11,7 mln parametrów), mimo że wariant (4, 4, 4) ma więcej bloków (12 vs 8). Wynika to z węższych etapów (16–64 kanały zamiast 64–512), prostszego stemu i głowicy na 10 klas oraz małego wejścia 1 × 28 × 28 zamiast 3 × 224 × 224.

Kierunki poprawy: powtórzenie eksperymentu dla kilku ziaren i podanie średniej z odchyleniem, dłuższy trening z harmonogramem lr, augmentacja danych, eksperyment na CIFAR-10 (in_ch=3) oraz sprawdzenie jeszcze głębszych sieci (np. (9, 9, 9)), w których degradacja sieci plain powinna być wyraźniejsza.
