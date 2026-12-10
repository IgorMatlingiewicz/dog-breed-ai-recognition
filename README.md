# AI Dog Breed Recognizer: rozpoznawanie 355 ras psów

Aplikacja webowa, która na podstawie zdjęcia rozpoznaje rasę psa. Zamiast popularnego zbioru Stanford Dogs (120 ras) model rozpoznaje **355 ras uznanych przez FCI**, w tym wiele rzadkich i bardzo do siebie podobnych.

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

## Struktura repozytorium

| Plik | Opis |
|---|---|
| `app.py` | aplikacja Gradio |
| `dog_breed_model_efficientnet.h5` | wytrenowany model (Git LFS, ~113 MB) |
| `class_names.json` | nazwy 355 klas w kolejności wyjść modelu |
| `breed_descriptions_simple.csv` | nazwa wyświetlana, krótki opis i link do Wikipedii dla każdej rasy |
| `notebooks/dog_breed_training_kaggle.ipynb` | trening i ewaluacja modelu w Kaggle |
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

## Testowanie

Szybki test bez przeglądarki: skrypt przepuszcza zdjęcia przez tę samą funkcję co aplikacja i wypisuje wynik.

```bash
python test_predict.py zdjecie.jpg
python test_predict.py folder_ze_zdjeciami/
```

Warto sprawdzić: popularne rasy, rzadkie rasy, mieszańce, zdjęcia bez psa (kot, samochód, człowiek) i zdjęcia z kilkoma psami.

## Ponowny trening

1. Utwórz nowy notebook w Kaggle i zaimportuj `notebooks/dog_breed_training_kaggle.ipynb`.
2. *Add Input*: dodaj zbiór zdjęć 355 ras psów (jeden podfolder na rasę) i, opcjonalnie, Stanford Dogs Dataset; włącz akcelerator GPU.
3. Uruchom wszystkie komórki.
4. Z zakładki *Output* pobierz `dog_breed_model_efficientnet.h5` i `class_names.json` i podmień je w repozytorium.
