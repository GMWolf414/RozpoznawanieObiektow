# Podsumowanie wyników — Lab 09

Urządzenie: cuda (Tesla T4); PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, OpenCV 4.14.0; kodek zapisu: mp4v; powtórzeń: 3

## Statystyki filmu

| parametr | wartość |
|---|---|
| plik | First Cup at the Desk ☕ Cozy Morning Coffee - SATOSHI #shorts.mp4 |
| kodek | h264 |
| rozdzielczosc | 720 x 1280 |
| fps_nominalny | 24.0 |
| klatki_metadane | 660 |
| klatki_odczytane | 660 |
| dlugosc_s_odczytane_przez_fps | 27.5 |
| dlugosc_s_metadane | 27.5 |
| max_odchylenie_pos_msec_ms | 0.0 |

## Odcinki (adnotacja)

| odcinek | poczatek_s | koniec_s | typ | klasy | dlugosc_s | klatka_od | klatka_do | liczba_klatek |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 5.0 | jeden | coffee mug | 5.0 | 0 | 119 | 120 |
| 1 | 5.0 | 6.5 | przejscie |  | 1.5 | 120 | 155 | 36 |
| 2 | 6.5 | 11.5 | jeden | computer keyboard | 5.0 | 156 | 275 | 120 |
| 3 | 11.5 | 12.5 | przejscie |  | 1.0 | 276 | 299 | 24 |
| 4 | 12.5 | 18.0 | kilka | coffee mug; computer keyboard | 5.5 | 300 | 431 | 132 |

## Zgodność top-1 (odcinki z jednym przedmiotem, N = 1)

| odcinek | przedzial_s | klasa_docelowa | model | klatki | trafienia_top1 | top1_% | trafienia_top3 | top3_% |
|---|---|---|---|---|---|---|---|---|
| 0 | [0, 5) | coffee mug | ResNet-50 | 120 | 0 | 0.0 | 0 | 0.0 |
| 0 | [0, 5) | coffee mug | MobileNetV3-Large | 120 | 0 | 0.0 | 0 | 0.0 |
| 2 | [6.5, 11.5) | computer keyboard | ResNet-50 | 120 | 0 | 0.0 | 0 | 0.0 |
| 2 | [6.5, 11.5) | computer keyboard | MobileNetV3-Large | 120 | 0 | 0.0 | 0 | 0.0 |
| razem |  |  | MobileNetV3-Large | 240 | 0 | 0.0 | 0 | 0.0 |
| razem |  |  | ResNet-50 | 240 | 0 | 0.0 | 0 | 0.0 |

## Ciągi błędów (odcinki z jednym przedmiotem)

**ResNet-50**: kl. 11–110 'window shade', kl. 156–218 'mousetrap', kl. 226–275 'notebook', kl. 112–116 'window shade', kl. 221–225 'window shade', kl. 1–3 'shoji', kl. 117–119 'potter's wheel', kl. 4–5 'window shade', kl. 6–7 'shoji', kl. 9–10 'shoji', kl. 219–220 'window screen', kl. 0–0 'matchstick', kl. 8–8 'window shade', kl. 111–111 'shower curtain'

- klatka 60: top-3 = window shade 13.9%, dining table 9.1%, desk 3.4%

- klatka 187: top-3 = mousetrap 5.4%, cup 3.7%, cardigan 3.5%

- klatka 250: top-3 = notebook 32.8%, laptop 15.1%, window screen 2.6%

**MobileNetV3-Large**: kl. 5–62 'window shade', kl. 73–109 'dining table', kl. 223–248 'window shade', kl. 249–264 'notebook', kl. 164–177 'quill', kl. 201–209 'quill', kl. 110–117 'window shade', kl. 64–70 'window shade', kl. 178–184 'crossword puzzle', kl. 269–275 'window shade', kl. 156–161 'crossword puzzle', kl. 1–4 'dining table', kl. 187–190 'quill', kl. 194–197 'quill', kl. 191–193 'crossword puzzle'

- klatka 33: top-3 = window shade 34.8%, dining table 27.4%, restaurant 4.1%

- klatka 91: top-3 = dining table 30.0%, window shade 24.1%, restaurant 4.1%

- klatka 235: top-3 = window shade 37.7%, notebook 9.8%, shoji 3.4%


## Odcinki z kilkoma przedmiotami i przejścia

| odcinek | przedzial_s | typ | klasy_w_kadrze | model | klatki | top1_z_klas_w_kadrze | zmiany_etykiety | najczestsze_top1 |
|---|---|---|---|---|---|---|---|---|
| 1 | [5, 6.5) | przejscie | — | ResNet-50 | 36 | 0 | 5 | cardigan (18); mousetrap (14); potter's wheel (4) |
| 1 | [5, 6.5) | przejscie | — | MobileNetV3-Large | 36 | 0 | 0 | crossword puzzle (36) |
| 3 | [11.5, 12.5) | przejscie | — | ResNet-50 | 24 | 0 | 0 | notebook (24) |
| 3 | [11.5, 12.5) | przejscie | — | MobileNetV3-Large | 24 | 0 | 0 | window shade (24) |
| 4 | [12.5, 18) | kilka | coffee mug; computer keyboard | ResNet-50 | 132 | 0 | 6 | notebook (124); window screen (5); pajama (2); window shade (1) |
| 4 | [12.5, 18) | kilka | coffee mug; computer keyboard | MobileNetV3-Large | 132 | 0 | 9 | notebook (115); window shade (9); crossword puzzle (4); wool (2) |

## Przepustowość potoku

| model | N | klatki_odczytane | wywolania_modelu | czas_mediana_s | kl_s_mediana | kl_s_min | kl_s_max | aktualizacje_etykiety_na_s | osiaga_FPS_kamery |
|---|---|---|---|---|---|---|---|---|---|
| MobileNetV3-Large | 1 | 660 | 660 | 17.55 | 37.6 | 35.7 | 38.1 | 24.0 | True |
| MobileNetV3-Large | 2 | 660 | 330 | 12.66 | 52.1 | 37.5 | 52.6 | 12.0 | True |
| MobileNetV3-Large | 4 | 660 | 165 | 9.99 | 66.1 | 56.9 | 75.4 | 6.0 | True |
| MobileNetV3-Large | 8 | 660 | 83 | 8.78 | 75.1 | 56.8 | 77.2 | 3.0 | True |
| ResNet-50 | 1 | 660 | 660 | 19.11 | 34.5 | 33.0 | 34.8 | 24.0 | True |
| ResNet-50 | 2 | 660 | 330 | 14.7 | 44.9 | 40.6 | 50.3 | 12.0 | True |
| ResNet-50 | 4 | 660 | 165 | 10.27 | 64.2 | 62.2 | 64.5 | 6.0 | True |
| ResNet-50 | 8 | 660 | 83 | 8.83 | 74.7 | 57.7 | 87.3 | 3.0 | True |

Najmniejsze sprawdzone N osiągające FPS nagrania: ResNet-50: 1; MobileNetV3-Large: 1

## Opóźnienie etykiety przy inferencji co N klatek

| model | odcinek | klasa | start_odcinka_klatka | N | pierwsza_poprawna_klatka | od_startu_odcinka_ms | opoznienie_vs_N1_klatki | opoznienie_vs_N1_ms |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 2 | computer keyboard | 156 | 1 | None | None | None | None |
| ResNet-50 | 2 | computer keyboard | 156 | 2 | None | None | None | None |
| ResNet-50 | 2 | computer keyboard | 156 | 4 | None | None | None | None |
| ResNet-50 | 2 | computer keyboard | 156 | 8 | None | None | None | None |
| MobileNetV3-Large | 2 | computer keyboard | 156 | 1 | None | None | None | None |
| MobileNetV3-Large | 2 | computer keyboard | 156 | 2 | None | None | None | None |
| MobileNetV3-Large | 2 | computer keyboard | 156 | 4 | None | None | None | None |
| MobileNetV3-Large | 2 | computer keyboard | 156 | 8 | None | None | None | None |

| model | N | klatki_rozne_od_N1 | %_rozne_od_N1 |
|---|---|---|---|
| ResNet-50 | 1 | 0 | 0.0 |
| ResNet-50 | 2 | 19 | 2.9 |
| ResNet-50 | 4 | 46 | 7.0 |
| ResNet-50 | 8 | 61 | 9.2 |
| MobileNetV3-Large | 1 | 0 | 0.0 |
| MobileNetV3-Large | 2 | 23 | 3.5 |
| MobileNetV3-Large | 4 | 62 | 9.4 |
| MobileNetV3-Large | 8 | 93 | 14.1 |
