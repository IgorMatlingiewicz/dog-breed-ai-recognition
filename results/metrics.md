# Wyniki ewaluacji modelu

Model: EfficientNetB3 (transfer learning), 355 ras FCI. Zbiór testowy: **1892 zdjęć**, nieużywanych w treningu ani do wyboru modelu (podział 70/15/15, stratyfikowany, seed 42; +12720 zdjęć Stanford Dogs tylko w zbiorze treningowym; lista zdjęć testowych potwierdzona plikiem `data_split.json` z treningu).

| Metryka | Wynik |
|---|---|
| Top-1 accuracy | **66.2%** |
| Top-3 accuracy | **84.1%** |
| Top-5 accuracy | 88.6% |
| Średnia accuracy na rasę | 65.8% |
| Losowe zgadywanie (1/355) | 0.3% |
| Rasy rozpoznane w 100% na teście | 82 |
| Rasy z 0% na teście | 18 |

Zbiór: 12613 zdjęć (8829 train / 1892 val / 1892 test; w treningu dodatkowo 12720 zdjęć Stanford Dogs), 28-100 zdjęć na rasę (średnio 36), źródło: [AtharvaTaras/Dog-Breeds-Dataset](https://github.com/AtharvaTaras/Dog-Breeds-Dataset) (commit `7164ba6`, CC-BY-4.0). Zbiór według autora zawiera ok. 2-7% duplikatów, więc część zdjęć testowych może mieć kopie w treningu.

![Accuracy](accuracy_summary.png)

## Krzywe uczenia

Z notebooka treningowego (`notebooks/dog_breed_training_kaggle.ipynb`): 10 epok samej głowy, potem fine-tuning (linia przerywana) zatrzymany przez early stopping po 29 epokach łącznie. Accuracy walidacyjna stabilizuje się na ok. 66% (top-3 ok. 83%), a treningowa dochodzi do ok. 91%; różnica to przeuczenie przy ok. 25 zdjęciach treningowych na rasę w zbiorze 355 ras.

![Krzywe uczenia](learning_curves.png)

## Próg pewności („rasa niepewna” w aplikacji)

| Próg | Zdjęcia oznaczone jako niepewne | Accuracy, gdy model jest pewny | Accuracy, gdy niepewny |
|---|---|---|---|
| 20% | 5.2% | 68.8% | 19.2% |
| 30% | 13.7% | 72.2% | 28.5% |
| 40% | 21.7% | 75.0% | 34.5% |
| 50% (aplikacja) | 31.4% | 78.2% | 40.1% |
| 60% | 38.8% | 81.6% | 42.0% |
| 70% | 45.8% | 83.6% | 45.6% |

![Pewność](confidence_histogram.png)

## Najczęściej mylone pary ras

| Prawdziwa rasa | Przewidziana | Pomyłki |
|---|---|---|
| Italian Short-Haired Segugio | Italian Rough-Haired Segugio | 5 |
| Schnauzer | Miniature Schnauzer | 4 |
| Great Gascony Blue | Small Blue Gascony | 4 |
| Staffordshire Bull Terrier | American Staffordshire Terrier | 4 |
| Istrian Wire-Haired Hound | Istrian Short-Haired Hound | 4 |
| French White and Orange Hound | Great Anglo-French White & Orange Hound | 4 |
| Estrela Mountain Dog | Leonberger | 4 |
| Serbian Tricolour Hound | Serbian Hound | 3 |
| French Tricolour Hound | Great Anglo-French Tricolour Hound | 3 |
| Small Swiss Hound | Swiss Hound | 3 |

## Najtrudniejsze rasy

| Rasa | Accuracy | Zdjęć w teście |
|---|---|---|
| Brazilian Tracker | 0% | 5 |
| Serbian Tricolour Hound | 0% | 5 |
| Polish Hunting Dog | 0% | 5 |
| Croatian Shepherd Dog | 0% | 5 |
| Medium-Sized Anglo-French Hound | 0% | 5 |
| East Siberian Laika | 0% | 5 |
| Norwegian Elkhound Black | 0% | 5 |
| Norrbottenspitz | 0% | 5 |
| French White and Orange Hound | 0% | 5 |
| French Tricolour Hound | 0% | 6 |

![Przykłady](example_predictions.png)

Pełne tabele: `per_class_accuracy.csv`, `confused_pairs.csv`, `threshold_analysis.csv`. Wygenerowane przez `notebooks/evaluate_model_kaggle.ipynb`.
