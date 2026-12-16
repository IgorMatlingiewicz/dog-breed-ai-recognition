---
title: AI Dog Breed Recognizer 🐕
sdk: gradio
sdk_version: 5.49.1
python_version: "3.11"
app_file: app.py
short_description: Rozpoznawanie 355 ras psów FCI (EfficientNetB3)
---

# AI Dog Breed Recognizer: rozpoznawanie 355 ras psów

Aplikacja webowa, która na podstawie zdjęcia rozpoznaje rasę psa. Zamiast popularnego zbioru Stanford Dogs (120 ras) model rozpoznaje **355 ras uznanych przez FCI**, w tym wiele rzadkich i bardzo do siebie podobnych.

**Demo online:** https://huggingface.co/spaces/IgorMatlingiewicz/dog-breed-ai-recognition (Hugging Face Spaces, darmowe CPU; pierwsze uruchomienie po uśpieniu trwa ok. 1 min).

## Co robi aplikacja

- użytkownik wgrywa zdjęcie,
- aplikacja pokazuje **3 najbardziej prawdopodobne rasy** z poziomem pewności,
- wyświetla **krótki opis** najbardziej prawdopodobnej rasy i **link do Wikipedii**,
- jeśli na zdjęciu **prawdopodobnie nie ma psa**, informuje o tym (i podaje, co według modelu jest na zdjęciu, np. „Siamese cat”), zamiast zawsze podawać jakąś rasę,
- jeśli pies jest, ale pewność rasy jest **zbyt niska** (domyślnie < 50%), pisze, że rasa jest niepewna (np. mieszaniec) i pokazuje 3 najbardziej podobne rasy.

### Dlaczego dwa modele

Sama pewność modelu ras słabo nadaje się do wykrywania, czy na zdjęciu jest pies. Przy 355 podobnych rasach prawdopodobieństwo rozkłada się na kilka z nich, więc wyraźne zdjęcie golden retrievera dostało tylko 13% (choć na 1. miejscu), a zdjęcie kota 39% („West Siberian Laika”). Dlatego aplikacja działa dwuetapowo:

1. **Czy to pies?** Ogólny model ImageNet (EfficientNetB0, wagi ImageNet, bez dotrenowywania) sumuje prawdopodobieństwa swoich 118 klas psów. Poniżej 50% oznacza „prawdopodobnie brak psa”. W testach psy dostawały 72–89%, a kot i samochód 2–3%.
2. **Jaka rasa?** Nasz model EfficientNetB3 (355 ras).

## Model

- **EfficientNetB3** z wagami ImageNet, **transfer learning** w TensorFlow/Keras,
- wejście 300×300 RGB (surowe piksele 0-255, normalizacja jest wbudowana w model),
- głowa: GlobalAveragePooling → BatchNormalization → Dropout(0.5) → Dense(355, softmax),
- trening dwuetapowy: najpierw sama głowa przy zamrożonym backbonie, potem fine-tuning ~100 górnych warstw z małym learning rate; Adam, categorical cross-entropy z label smoothing 0.1, augmentacja (odbicia, obroty, zoom, przesunięcia, kontrast).

Zbiór 355 ras ma mało zdjęć na rasę, przez co obecny model myli nawet popularne rasy (np. beagle → beagle harrier). Notebook może więc dołączyć do treningu zdjęcia ze [Stanford Dogs](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset) dla ~105 ras wspólnych z naszymi (do 120 dodatkowych zdjęć na rasę, tylko do zbioru treningowego). Wagi klas wyrównują wpływ ras z różną liczbą zdjęć, a walidacja i test zostają z oryginalnego zbioru, więc wyniki da się porównać z poprzednim modelem.

Trening odbywa się w **Kaggle Notebooks** (GPU), patrz [notebooks/dog_breed_training_kaggle.ipynb](notebooks/dog_breed_training_kaggle.ipynb). Notebook zawiera też ewaluację (top-1 i top-3 accuracy, najczęściej mylone rasy, analiza progu pewności) i eksportuje pliki potrzebne aplikacji.

## Wyniki

Zbiór testowy: **1892 zdjęcia** (15% zbioru, stratyfikowany podział 70/15/15, seed 42), nieużywane w treningu ani do wyboru modelu. Pełny raport: [results/metrics.md](results/metrics.md).

| Metryka | Wynik |
|---|---|
| Top-1 accuracy | **66.2%** |
| Top-3 accuracy | **84.1%** |
| Top-5 accuracy | 88.6% |
| Średnia accuracy na rasę | 65.8% |
| Losowe zgadywanie (1/355) | 0.3% |
| Rasy rozpoznane w 100% / w 0% | 82 / 18 |

Próg pewności 50% użyty w aplikacji oznacza jako „rasa niepewna” 31% zdjęć testowych. Gdy model jest pewny, ma rację w **78%** przypadków, gdy niepewny tylko w 40% (pełna tabela progów w raporcie).

![Accuracy](results/accuracy_summary.png)

Najczęściej mylone są rasy blisko spokrewnione, np. Schnauzer → Miniature Schnauzer, Staffordshire Bull Terrier → American Staffordshire Terrier, Italian Short-Haired → Rough-Haired Segugio.

## Ograniczenia

- **Podobne rasy.** Model myli rasy, które różnią się głównie rozmiarem lub sierścią, także popularne, np. **beagle → beagle harrier**, sznaucer → sznaucer miniaturowy. Dlatego aplikacja pokazuje top-3, a top-3 accuracy (84%) jest dużo wyższa niż top-1 (66%).
- **Mało danych.** Średnio ok. 25 zdjęć treningowych na rasę (28-100 zdjęć na rasę w całym zbiorze). Widać przeuczenie: ok. 91% accuracy na treningu wobec ok. 66% na walidacji. 18 rzadkich ras nie zostało rozpoznanych ani razu na teście.
- **Duplikaty w zbiorze.** Według autora zbioru ok. 2-7% zdjęć to duplikaty, więc część zdjęć testowych może mieć kopie w treningu i wynik może być nieco zawyżony.
- **Mieszańce i rasy spoza listy.** Model zawsze wybiera jedną z 355 ras FCI. Mieszańca rozpozna najwyżej jako „rasa niepewna” z podobnymi rasami.
- **Wykrywanie psa** opiera się na ogólnym modelu ImageNet i progu 50%. Nietypowe ujęcia (np. sam fragment psa, rysunek) mogą zostać odrzucone, a zwierzęta podobne do psa (wilk, lis) mogą przejść dalej.
- **Jeden pies na zdjęciu.** Przy kilku psach wynik dotyczy całego obrazu, a nie poszczególnych psów.
- **Demo na darmowym CPU** w Hugging Face Spaces: predykcja trwa 1-3 s, a uśpiony Space startuje ok. minuty.

## Struktura repozytorium

| Plik | Opis |
|---|---|
| `app.py` | aplikacja Gradio |
| `dog_breed_model_efficientnet.h5` | wytrenowany model (Git LFS, ~46 MB) |
| `class_names.json` | nazwy 355 klas w kolejności wyjść modelu |
| `breed_descriptions_simple.csv` | nazwa wyświetlana, krótki opis i link do Wikipedii dla każdej rasy |
| `notebooks/dog_breed_training_kaggle.ipynb` | trening modelu w Kaggle |
| `notebooks/evaluate_model_kaggle.ipynb` | ewaluacja na zbiorze testowym, generuje `results/` |
| `results/` | metryki, wykresy i tabele z ewaluacji |
| `scripts/export_flat_h5.py` | eksport modelu do `.h5` zgodnego z Keras 3.10+ |
| `scripts/deploy_hf_space.py` | wdrożenie aplikacji na Hugging Face Spaces |
| `test_predict.py` | test modelu w konsoli, bez interfejsu webowego |
| `requirements.txt` | zależności |

## Uruchomienie lokalne

Wymagany Python 3.10-3.12 oraz [Git LFS](https://git-lfs.com/) (do pobrania pliku modelu).

```bash
git lfs install
git clone https://github.com/IgorMatlingiewicz/dog-breed-ai-recognition.git
cd dog-breed-ai-recognition

python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python app.py
```

Aplikacja uruchomi się pod adresem http://127.0.0.1:7860. Przy pierwszym uruchomieniu pobierze wagi detektora psów (~20 MB, potrzebny internet).

Progi można zmienić bez edycji kodu: `DOG_THRESHOLD` (domyślnie 0.5) i `CONFIDENCE_THRESHOLD` (domyślnie 0.5), np. w PowerShell: `$env:CONFIDENCE_THRESHOLD="0.4"; python app.py`.

## Wdrożenie na Hugging Face Spaces

Aplikacja działa w Spaces bez zmian w kodzie: nagłówek YAML na początku tego pliku konfiguruje Space (Gradio, `app.py`), a zależności instalują się z `requirements.txt`. Model (~46 MB) trafia do Space'a jako plik LFS.

```bash
git lfs pull                      # upewnij się, że model nie jest tylko wskaźnikiem LFS
pip install huggingface_hub
huggingface-cli login             # token z uprawnieniem "write"
python scripts/deploy_hf_space.py IgorMatlingiewicz/dog-breed-ai-recognition
```

Skrypt tworzy Space przy pierwszym uruchomieniu i aktualizuje go przy kolejnych, wysyłając tylko pliki potrzebne aplikacji. Build trwa kilka minut, postęp widać w zakładce *Logs* Space'a. Space jest zapasowym demem, gdyby lokalne uruchomienie zawiodło.

## Testowanie

Szybki test bez przeglądarki: skrypt przepuszcza zdjęcia przez tę samą funkcję co aplikacja i wypisuje wynik.

```bash
python test_predict.py zdjecie.jpg
python test_predict.py folder_ze_zdjeciami/
```

Warto sprawdzić: popularne rasy, rzadkie rasy, mieszańce, zdjęcia bez psa (kot, samochód, człowiek) i zdjęcia z kilkoma psami.



## Zespół i podział pracy

| Osoba | Zakres prac |
|---|---|
| Igor Matlingiewicz | start projektu: przygotowanie danych, trening modelu EfficientNetB3 w Kaggle, aplikacja Gradio (`app.py`), wykrywanie psa, opisy ras |
| Alicja Gołos | ewaluacja modelu: ponowny trening, wyniki na potwierdzonym zbiorze testowym, raport w `results/` |
| Konrad Salej| wdrożenie na Hugging Face Spaces, README|
| Nadia Domagała| testy aplikacji na własnych zdjęciach i opisanie ich wyników|
