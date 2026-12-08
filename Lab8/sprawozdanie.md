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

*[Uzupełniane automatycznie przez notatnik `lab08_resnet.ipynb` (sekcja 12) po uruchomieniu treningu.]*

### 3.2. Trafność testowa

*[Uzupełniane automatycznie przez notatnik `lab08_resnet.ipynb` (sekcja 12) po uruchomieniu treningu.]*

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

*[Uzupełniane automatycznie przez notatnik `lab08_resnet.ipynb` (sekcja 12) po uruchomieniu treningu.]*

**Normy gradientów w pierwszych warstwach:**

![Normy gradientów](grad_norms.png)

*[Uzupełniane automatycznie przez notatnik `lab08_resnet.ipynb` (sekcja 12) po uruchomieniu treningu.]*

## 4. Analiza i interpretacja

*[Uzupełniane automatycznie przez notatnik `lab08_resnet.ipynb` (sekcja 12) po uruchomieniu treningu.]*

Ograniczenia: każdy wariant trenowano jednokrotnie (jedno ziarno), więc różnice trafności testowej rzędu dziesiątych części punktu procentowego mieszczą się w typowym rozrzucie między uruchomieniami. Liczba epok (10) jest niewielka, a badane sieci są płytkie w porównaniu z eksperymentami He i in. (20–56 warstw na CIFAR-10), dlatego zjawisko degradacji może być słabiej widoczne niż w literaturze. FashionMNIST jest prostym zbiorem, na którym wszystkie modele osiągają wysoką trafność, co zmniejsza różnice między nimi.

## 5. Wnioski

*[Uzupełniane automatycznie przez notatnik `lab08_resnet.ipynb` (sekcja 12) po uruchomieniu treningu.]*

Kierunki poprawy: powtórzenie eksperymentu dla kilku ziaren i podanie średniej z odchyleniem, dłuższy trening z harmonogramem lr, augmentacja danych, eksperyment na CIFAR-10 (`in_ch=3`) oraz sprawdzenie jeszcze głębszych sieci (np. (9, 9, 9)), w których degradacja sieci plain powinna być wyraźniejsza.
