# Podsumowanie wyników — Lab 10

Urządzenie: cuda (Tesla T4); PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130

Zbiór: vencerlanz09/healthy-and-bleached-corals-image-classification; katalog: /kaggle/input/healthy-and-bleached-corals-image-classification

Konfiguracja: {"DEVICE_NAME": "Tesla T4", "KAGGLE_DATASET": "vencerlanz09/healthy-and-bleached-corals-image-classification", "LOCAL_DATA": null, "SEED": 42, "SPLIT": [0.7, 0.15, 0.15], "DUP_HAMMING": 12, "MIN_PER_CLASS": 10, "BATCH_SIZE": 32, "EPOCHS": 10, "LR_FE": 0.001, "LR_FT": 0.0001, "NUM_WORKERS": 2, "RUN_EXTRA_EFFICIENTNET": true, "RUN_EXTRA_STAGED": true, "RUN_EXTRA_SCRATCH": true, "STAGED_EPOCHS": 4, "LR_SCRATCH": 0.001}

Klasy (indeks): {'bleached_corals': 0, 'healthy_corals': 1}

Grupy niemal identycznych zdjęć (dHash 256 bit, Hamming <= 12): 19 grup, 41 zdjęć

## Liczebność klas w podziale

| klasa | train | val | test | razem |
|---|---|---|---|---|
| bleached_corals | 339 | 73 | 73 | 485 |
| healthy_corals | 320 | 68 | 50 | 438 |
| razem | 659 | 141 | 123 | 923 |

## Wyniki — warianty obowiązkowe

| wariant | architektura | strategia | LR | epoki | uczone_parametry | wybrana_epoka | val_acc_% | test_acc_% | bledy_test | czas_treningu_s |
|---|---|---|---|---|---|---|---|---|---|---|
| R18 ekstrakcja cech | ResNet-18 | ekstrakcja cech | 0.001 | 10 | 1026 | 8 | 82.98 | 67.48 | 40 | 25.9 |
| R18 fine-tuning | ResNet-18 | fine-tuning | 0.0001 | 10 | 11177538 | 7 | 85.11 | 72.36 | 34 | 26.7 |

## Trafność testowa w klasach

| klasa | zdjecia_test | R18 ekstrakcja cech: bledy | R18 ekstrakcja cech: acc_% | R18 fine-tuning: bledy | R18 fine-tuning: acc_% |
|---|---|---|---|---|---|
| bleached_corals | 73 | 30 | 58.9 | 33 | 54.8 |
| healthy_corals | 50 | 10 | 80.0 | 1 | 98.0 |

Pomyłki testowe (część wspólna): {'tylko_ekstrakcja_cech': 15, 'tylko_fine_tuning': 9, 'oba': 25}

## Historia treningu (wszystkie epoki)

| wariant | epoka | train_loss | train_acc | val_loss | val_acc | czas_od_startu_s |
|---|---|---|---|---|---|---|
| R18 ekstrakcja cech | 1 | 0.6808 | 0.5463 | 0.5903 | 0.6525 | 4.3793 |
| R18 ekstrakcja cech | 2 | 0.5941 | 0.6813 | 0.5166 | 0.7801 | 6.5347 |
| R18 ekstrakcja cech | 3 | 0.5525 | 0.7086 | 0.4916 | 0.8014 | 10.947 |
| R18 ekstrakcja cech | 4 | 0.5297 | 0.7223 | 0.4871 | 0.766 | 12.9696 |
| R18 ekstrakcja cech | 5 | 0.4973 | 0.7587 | 0.4618 | 0.7872 | 14.8401 |
| R18 ekstrakcja cech | 6 | 0.4934 | 0.7678 | 0.455 | 0.7872 | 16.6951 |
| R18 ekstrakcja cech | 7 | 0.4838 | 0.7754 | 0.4472 | 0.7943 | 18.5319 |
| R18 ekstrakcja cech | 8 | 0.4759 | 0.7876 | 0.4305 | 0.8298 | 20.4595 |
| R18 ekstrakcja cech | 9 | 0.4464 | 0.7997 | 0.4244 | 0.8156 | 23.6198 |
| R18 ekstrakcja cech | 10 | 0.4562 | 0.7982 | 0.4266 | 0.7943 | 25.8767 |
| R18 fine-tuning | 1 | 0.5812 | 0.6904 | 0.3681 | 0.8156 | 2.7943 |
| R18 fine-tuning | 2 | 0.4171 | 0.8134 | 0.3553 | 0.8298 | 5.1447 |
| R18 fine-tuning | 3 | 0.3661 | 0.8392 | 0.3776 | 0.7943 | 7.5693 |
| R18 fine-tuning | 4 | 0.3078 | 0.8695 | 0.4076 | 0.773 | 10.4552 |
| R18 fine-tuning | 5 | 0.2421 | 0.9044 | 0.4025 | 0.844 | 13.6362 |
| R18 fine-tuning | 6 | 0.2375 | 0.9014 | 0.4959 | 0.8085 | 15.9922 |
| R18 fine-tuning | 7 | 0.1944 | 0.9226 | 0.5215 | 0.8511 | 18.3755 |
| R18 fine-tuning | 8 | 0.2173 | 0.915 | 0.5211 | 0.8227 | 20.779 |
| R18 fine-tuning | 9 | 0.2002 | 0.9135 | 0.7095 | 0.7305 | 23.2743 |
| R18 fine-tuning | 10 | 0.1913 | 0.9196 | 0.4992 | 0.844 | 26.7072 |

## Wszystkie warianty

| wariant | architektura | strategia | LR | epoki | uczone_parametry | wybrana_epoka | val_acc_% | test_acc_% | bledy_test | czas_treningu_s |
|---|---|---|---|---|---|---|---|---|---|---|
| R18 ekstrakcja cech | ResNet-18 | ekstrakcja cech | 0.001 | 10 | 1026 | 8 | 82.98 | 67.48 | 40 | 25.9 |
| R18 fine-tuning | ResNet-18 | fine-tuning | 0.0001 | 10 | 11177538 | 7 | 85.11 | 72.36 | 34 | 26.7 |
| EffB0 ekstrakcja cech | EfficientNet-B0 | ekstrakcja cech | 0.001 | 10 | 2562 | 10 | 85.11 | 75.61 | 30 | 21.8 |
| EffB0 fine-tuning | EfficientNet-B0 | fine-tuning | 0.0001 | 10 | 4010110 | 7 | 90.07 | 74.8 | 31 | 39.5 |
| R18 głowica → fine-tuning | ResNet-18 | etapowo: głowica 8 ep. + FT | 0.0001 | 4 | 11177538 | 3 | 84.4 | 77.24 | 28 | 12.8 |
| Własna CNN od zera | SmallCNN (5 bloków) | od zera, losowe wagi | 0.001 | 10 | 979746 | 9 | 81.56 | 65.04 | 43 | 25.2 |

## Krótki fine-tuning po treningu głowicy

| test_acc_przed_% | test_acc_po_% | zmiana_pp | czas_dostrajania_s | czas_lacznie_z_glowica_s | val_acc_przed_% | val_acc_po_% |
|---|---|---|---|---|---|---|
| 67.48 | 77.24 | 9.76 | 12.8 | 38.7 | 82.98 | 84.4 |

## Pomyłki na zbiorze testowym

| indeks_test | prawda | R18 ekstrakcja cech | R18 ekstrakcja cech pewnosc | R18 fine-tuning | R18 fine-tuning pewnosc |
|---|---|---|---|---|---|
| 0 | bleached_corals | healthy_corals | 0.752 | healthy_corals | 0.973 |
| 1 | bleached_corals | healthy_corals | 0.631 | healthy_corals | 0.955 |
| 2 | bleached_corals | healthy_corals | 0.57 | healthy_corals | 0.61 |
| 3 | bleached_corals | healthy_corals | 0.902 | healthy_corals | 0.981 |
| 4 | bleached_corals | healthy_corals | 0.572 | bleached_corals | 0.984 |
| 6 | bleached_corals | healthy_corals | 0.972 | healthy_corals | 1.0 |
| 9 | bleached_corals | healthy_corals | 0.699 | healthy_corals | 0.999 |
| 11 | bleached_corals | healthy_corals | 0.765 | healthy_corals | 0.842 |
| 18 | bleached_corals | healthy_corals | 0.851 | healthy_corals | 0.671 |
| 20 | bleached_corals | bleached_corals | 0.564 | healthy_corals | 0.582 |
| 21 | bleached_corals | bleached_corals | 0.514 | healthy_corals | 0.999 |
| 22 | bleached_corals | healthy_corals | 0.582 | healthy_corals | 0.995 |
| 23 | bleached_corals | healthy_corals | 0.612 | healthy_corals | 0.621 |
| 24 | bleached_corals | bleached_corals | 0.585 | healthy_corals | 0.937 |
| 26 | bleached_corals | healthy_corals | 0.617 | healthy_corals | 0.778 |
| 32 | bleached_corals | bleached_corals | 0.571 | healthy_corals | 0.507 |
| 37 | bleached_corals | healthy_corals | 0.857 | healthy_corals | 0.938 |
| 38 | bleached_corals | healthy_corals | 0.849 | healthy_corals | 0.98 |
| 39 | bleached_corals | healthy_corals | 0.559 | bleached_corals | 0.999 |
| 40 | bleached_corals | healthy_corals | 0.932 | healthy_corals | 1.0 |
| 41 | bleached_corals | healthy_corals | 0.624 | healthy_corals | 0.971 |
| 43 | bleached_corals | healthy_corals | 0.646 | bleached_corals | 0.892 |
| 44 | bleached_corals | bleached_corals | 0.717 | healthy_corals | 0.962 |
| 48 | bleached_corals | healthy_corals | 0.638 | healthy_corals | 0.888 |
| 49 | bleached_corals | healthy_corals | 0.619 | healthy_corals | 0.998 |
| 51 | bleached_corals | healthy_corals | 0.615 | healthy_corals | 0.781 |
| 52 | bleached_corals | healthy_corals | 0.908 | healthy_corals | 1.0 |
| 53 | bleached_corals | healthy_corals | 0.842 | healthy_corals | 1.0 |
| 54 | bleached_corals | healthy_corals | 0.862 | healthy_corals | 0.813 |
| 55 | bleached_corals | healthy_corals | 0.62 | bleached_corals | 0.786 |
| 63 | bleached_corals | bleached_corals | 0.883 | healthy_corals | 0.688 |
| 65 | bleached_corals | healthy_corals | 0.738 | healthy_corals | 0.881 |
| 66 | bleached_corals | healthy_corals | 0.576 | bleached_corals | 0.652 |
| 67 | bleached_corals | healthy_corals | 0.673 | healthy_corals | 0.992 |
| 69 | bleached_corals | healthy_corals | 0.612 | healthy_corals | 0.966 |
| 70 | bleached_corals | healthy_corals | 0.516 | healthy_corals | 0.996 |
| 71 | bleached_corals | bleached_corals | 0.513 | healthy_corals | 0.948 |
| 72 | bleached_corals | bleached_corals | 0.596 | healthy_corals | 0.707 |
| 76 | healthy_corals | healthy_corals | 0.556 | bleached_corals | 0.529 |
| 83 | healthy_corals | bleached_corals | 0.624 | healthy_corals | 1.0 |


Ścieżki zdjęć z pomyłkami: zob. pomylki_test.csv
