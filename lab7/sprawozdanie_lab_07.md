# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów  
**Zajęcia nr / temat:** 7 / Gotowe architektury CNN — przegląd i porównanie  
**Autor / grupa:** Oskar Pietrzak / …  
**Data:** 25.11.2026

## 1. Cel ćwiczenia

Porównano cztery gotowe sieci CNN pod względem dokładności klasyfikacji, liczby parametrów i czasu inferencji. Sprawdzono, jak wypadają na tych samych 15 zdjęciach i które architektury nadają się do zastosowań serwerowych oraz do pracy na urządzeniu edge.

## 2. Metoda i implementacja

Benchmark wykonano w [notebooku laboratoryjnym](laboratorium_07.ipynb) w PyTorch 2.7.1 i torchvision 0.22.1. Wykorzystano SqueezeNet 1.1, MobileNetV3-small, EfficientNet-B0 oraz ResNet-18 z wagami `IMAGENET1K_V1`. Każdy model pracował w trybie `eval()` i otrzymał własny preprocessing `weights.transforms()`. Modele zwracały ranking wszystkich 1000 klas. Top-1, top-3 i top-5 to odsetki zdjęć, których etykieta znalazła się w pierwszej, trzech lub pięciu najwyżej ocenionych klasach. Liczbę parametrów odczytano z `weights.meta["num_params"]`.

Źródłem zdjęć jest [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) autorstwa Parkhiego i in., na licencji CC BY-SA 4.0. Wybrano po jednym zdjęciu z 15 ras i przypisano klasy ImageNet-1K na podstawie ras zapisanych w nazwach plików przed uruchomieniem modeli.

| Zdjęcie | Źródło | Klasa referencyjna ImageNet-1K |
|---|---|---|
| [beagle_1.jpg](zdjecia/beagle_1.jpg) | [Oxford-IIIT Pet][ox], `images/beagle_1.jpg` | beagle |
| [boxer_1.jpg](zdjecia/boxer_1.jpg) | [Oxford-IIIT Pet][ox], `images/boxer_1.jpg` | boxer |
| [chihuahua_1.jpg](zdjecia/chihuahua_1.jpg) | [Oxford-IIIT Pet][ox], `images/chihuahua_1.jpg` | Chihuahua |
| [english_cocker_spaniel_1.jpg](zdjecia/english_cocker_spaniel_1.jpg) | [Oxford-IIIT Pet][ox], `images/english_cocker_spaniel_1.jpg` | cocker spaniel |
| [german_shorthaired_1.jpg](zdjecia/german_shorthaired_1.jpg) | [Oxford-IIIT Pet][ox], `images/german_shorthaired_1.jpg` | German short-haired pointer |
| [great_pyrenees_1.jpg](zdjecia/great_pyrenees_1.jpg) | [Oxford-IIIT Pet][ox], `images/great_pyrenees_1.jpg` | Great Pyrenees |
| [japanese_chin_1.jpg](zdjecia/japanese_chin_1.jpg) | [Oxford-IIIT Pet][ox], `images/japanese_chin_1.jpg` | Japanese spaniel |
| [keeshond_1.jpg](zdjecia/keeshond_1.jpg) | [Oxford-IIIT Pet][ox], `images/keeshond_1.jpg` | keeshond |
| [leonberger_1.jpg](zdjecia/leonberger_1.jpg) | [Oxford-IIIT Pet][ox], `images/leonberger_1.jpg` | Leonberg |
| [newfoundland_1.jpg](zdjecia/newfoundland_1.jpg) | [Oxford-IIIT Pet][ox], `images/newfoundland_1.jpg` | Newfoundland |
| [pomeranian_1.jpg](zdjecia/pomeranian_1.jpg) | [Oxford-IIIT Pet][ox], `images/pomeranian_1.jpg` | Pomeranian |
| [pug_1.jpg](zdjecia/pug_1.jpg) | [Oxford-IIIT Pet][ox], `images/pug_1.jpg` | pug |
| [saint_bernard_1.jpg](zdjecia/saint_bernard_1.jpg) | [Oxford-IIIT Pet][ox], `images/saint_bernard_1.jpg` | Saint Bernard |
| [samoyed_1.jpg](zdjecia/samoyed_1.jpg) | [Oxford-IIIT Pet][ox], `images/samoyed_1.jpg` | Samoyed |
| [yorkshire_terrier_1.jpg](zdjecia/yorkshire_terrier_1.jpg) | [Oxford-IIIT Pet][ox], `images/yorkshire_terrier_1.jpg` | Yorkshire terrier |

[ox]: https://s3.amazonaws.com/fast-ai-imageclas/oxford-iiit-pet.tgz

Inferencję zmierzono na CPU Intel Xeon Platinum 8573C, przy jednym wątku PyTorch i rozmiarze paczki równym 1. Dla każdego modelu wykonano dwa pełne przebiegi rozgrzewkowe po 15 zdjęciach oraz pięć mierzonych przebiegów. Pomiar obejmował wywołania `forward` wraz z narzutem pętli. Wczytanie zdjęć, transformacje, przeniesienie tensorów i sortowanie predykcji odbywały się poza pomiarem. Czas podzielono przez 75 przetworzonych obrazów.

Do ponownego uruchomienia należy rozpakować komplet plików, otworzyć notebook z katalogu zawierającego folder `zdjecia` i użyć środowiska z pakietami `torch`, `torchvision` i `matplotlib`. Przy pierwszym uruchomieniu torchvision pobiera wagi.

## 3. Wyniki

| Model | Parametry | Top-1 | Top-3 | Top-5 | Czas [ms/obraz] |
|---|---:|---:|---:|---:|---:|
| SqueezeNet 1.1 | 1 235 496 | 80,0% | 100,0% | 100,0% | 26,13 |
| MobileNetV3-small | 2 542 856 | 93,3% | 100,0% | 100,0% | 6,61 |
| EfficientNet-B0 | 5 288 548 | 93,3% | 100,0% | 100,0% | 23,20 |
| ResNet-18 | 11 689 512 | 100,0% | 100,0% | 100,0% | 44,50 |

![Dokładność top-1 względem liczby parametrów](pareto_lab_07.png)

Na froncie Pareto znajdują się **SqueezeNet 1.1, MobileNetV3-small i ResNet-18**. Każdy z nich przynosi wzrost top-1 względem mniejszego modelu z frontu. EfficientNet-B0 uzyskał taką samą dokładność top-1 jak MobileNetV3-small przy ponad dwukrotnie większej liczbie parametrów. Punktem odniesienia była najmniejsza sieć, SqueezeNet 1.1, która poprawnie rozpoznała w top-1 12 z 15 zdjęć. MobileNetV3-small i EfficientNet-B0 osiągnęły po 14 trafień, a ResNet-18 uzyskał 15.

## 4. Analiza i interpretacja

Tabela obejmuje wszystkie zdjęcia, na których co najmniej jeden model popełnił błąd top-1. W komórkach podano pierwszą predykcję i pozycję klasy referencyjnej w rankingu.

| Zdjęcie | Klasa referencyjna | SqueezeNet 1.1 | MobileNetV3-small | EfficientNet-B0 | ResNet-18 |
|---|---|---|---|---|---|
| [english_cocker_spaniel_1.jpg](zdjecia/english_cocker_spaniel_1.jpg) | cocker spaniel | toy poodle (2.) | cocker spaniel (1.) | cocker spaniel (1.) | cocker spaniel (1.) |
| [german_shorthaired_1.jpg](zdjecia/german_shorthaired_1.jpg) | German short-haired pointer | German short-haired pointer (1.) | German short-haired pointer (1.) | bluetick (2.) | German short-haired pointer (1.) |
| [japanese_chin_1.jpg](zdjecia/japanese_chin_1.jpg) | Japanese spaniel | papillon (2.) | Japanese spaniel (1.) | Japanese spaniel (1.) | Japanese spaniel (1.) |
| [keeshond_1.jpg](zdjecia/keeshond_1.jpg) | keeshond | keeshond (1.) | groenendael (2.) | keeshond (1.) | keeshond (1.) |
| [leonberger_1.jpg](zdjecia/leonberger_1.jpg) | Leonberg | Irish setter (2.) | Leonberg (1.) | Leonberg (1.) | Leonberg (1.) |

- **Cocker spaniel.** SqueezeNet wskazał pudla toy (`toy poodle`). Kręcona, ciemna sierść i zbliżenie pyska mogły zwiększyć podobieństwo do pudla.
- **Wyżeł niemiecki krótkowłosy.** EfficientNet wskazał `bluetick`. Pies jest sfotografowany od tyłu, a nakrapiana sierść jest cechą widoczną u obu ras.
- **Chin japoński.** SqueezeNet wskazał `papillon`. Mały pies ma biało-rude umaszczenie i długie włosy przy uszach, co mogło utrudnić rozróżnienie ras.
- **Keeshond.** MobileNet wskazał `groenendael`. Zbliżenie eksponuje ciemną sierść i stojące uszy, a sylwetka oraz ogon pozostają poza kadrem.
- **Leonberger.** SqueezeNet wskazał `Irish setter`. Ruda sierść i opadające uszy mogły sprzyjać tej pomyłce, a portret ogranicza widoczność cech budowy całego ciała.

W każdym z pięciu przypadków błędnie klasyfikujący model umieścił właściwą klasę na drugim miejscu, a trzy pozostałe podały ją jako pierwszą. Wyjaśnienia na podstawie kadru są hipotezami. Zestaw obejmuje 15 zdjęć psów, po jednym na rasę. Jedno trafienie zmienia dokładność o około 6,7 p.p., a wyniki dotyczą tej konkretnej próbki.

## 5. Wnioski

- **Serwer — ResNet-18.** Uzyskał najwyższe top-1, 15 z 15 trafień. Kosztem tego wyniku były największa liczba parametrów i najdłuższy czas inferencji w badanej konfiguracji.
- **Edge / wideo — MobileNetV3-small.** Uzyskał najkrótszy czas inferencji, 6,61 ms/obraz, przy 2,54 mln parametrów i 14 z 15 trafień w top-1. Wydajność całego toru wideo zależy także od preprocessingu i docelowego urządzenia.
- Ocenę można rozszerzyć o więcej zdjęć każdej klasy, obiekty inne niż psy i powtórzenie pomiarów na docelowym urządzeniu edge.

---

## Kryteria oceny (rubryka)

| Element | Waga |
|---|---:|
| Poprawność implementacji | 40% |
| Wyniki i ich interpretacja | 30% |
| Czytelność kodu (PEP8, komentarze) | 20% |
| Wnioski | 10% |

Próg zaliczenia sprawozdań (O1): 90%. Oddanie: do tygodnia po zajęciach.
