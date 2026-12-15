"""Eksport wytrenowanego modelu do dog_breed_model_efficientnet.h5 używanego przez app.py.

Dlaczego nie wystarczy .h5 zapisany w notebooku treningowym:
  W notebooku EfficientNetB3 jest zagnieżdżonym podmodelem. Keras 3 zapisuje taki model do .h5,
  ale po wczytaniu warstwa Normalization ma mean=0 / variance=1 (stałe nie są odtwarzane z wag),
  więc wejście nie jest normalizowane i top-1 na teście spada z 66,2% do 61,8%.
  Model "płaski" (warstwy EfficientNet bezpośrednio w modelu) wczytuje się z .h5 poprawnie.

Dlaczego dwa kroki:
  .h5 zapisany nowszym Keras nie wczytuje się w starszym (np. 3.14 dopisuje do BatchNormalization
  parametry renorm, 3.13 do Dense quantization_config). Plik w repo jest więc zapisany w Keras 3.10,
  a nowsze wersje (sprawdzone 3.10, 3.13, 3.14) wczytują go z identycznymi predykcjami.

Użycie:
  # krok 1: Keras, w którym da się wczytać best_model.keras (np. 3.13 jak w Kaggle)
  python scripts/export_flat_h5.py dump best_model.keras weights.npz
  # krok 2: najstarszy wspierany Keras (3.10)
  python scripts/export_flat_h5.py build weights.npz dog_breed_model_efficientnet.h5
"""
import sys

import keras
import numpy as np

IMG_SIZE = 300
NUM_CLASSES = 355


def build_flat_model():
    base = keras.applications.EfficientNetB3(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    x = keras.layers.GlobalAveragePooling2D(name="avg_pool")(base.output)
    x = keras.layers.BatchNormalization(name="head_bn")(x)
    x = keras.layers.Dropout(0.5, name="head_dropout")(x)
    out = keras.layers.Dense(NUM_CLASSES, activation="softmax", name="breeds")(x)
    return keras.Model(base.input, out, name="dog_breed_efficientnetb3")


def sample_input():
    return np.random.default_rng(0).uniform(0, 255, (4, IMG_SIZE, IMG_SIZE, 3)).astype("float32")


def dump(src, dst):
    """best_model.keras (model z zagnieżdżonym EfficientNet) -> wagi płaskiego modelu w .npz."""
    nested = keras.models.load_model(src, compile=False)
    base = nested.get_layer("efficientnetb3")
    flat = build_flat_model()
    for layer in base.layers:
        if layer.weights:
            flat.get_layer(layer.name).set_weights(layer.get_weights())
    for name in ["head_bn", "breeds"]:
        flat.get_layer(name).set_weights(nested.get_layer(name).get_weights())
    flat.get_layer("normalization").finalize_state()

    x = sample_input()
    diff = float(np.abs(nested.predict(x, verbose=0) - flat.predict(x, verbose=0)).max())
    assert diff < 1e-4, f"płaski model różni się od oryginału: {diff}"
    weights = {f"{l.name}::{i}": w for l in flat.layers for i, w in enumerate(l.get_weights())}
    np.savez(dst, **weights)
    np.save(dst + ".reference_predictions.npy", nested.predict(x, verbose=0))
    print(f"OK: {len(weights)} tablic wag -> {dst} (keras {keras.__version__})")


def build(src, dst):
    """Wagi z .npz -> płaski model zapisany jako .h5 w bieżącej wersji Keras."""
    weights = np.load(src)
    flat = build_flat_model()
    used = 0
    for layer in flat.layers:
        n = len(layer.get_weights())
        if n:
            layer.set_weights([weights[f"{layer.name}::{i}"] for i in range(n)])
            used += n
    assert used == len(weights.files), (used, len(weights.files))
    flat.get_layer("normalization").finalize_state()
    flat.save(dst)

    reloaded = keras.models.load_model(dst, compile=False)
    reference = np.load(src + ".reference_predictions.npy")
    diff = float(np.abs(reloaded.predict(sample_input(), verbose=0) - reference).max())
    assert diff < 1e-4, f"wczytany .h5 różni się od oryginału: {diff}"
    print(f"OK: {dst} (keras {keras.__version__}), różnica vs best_model.keras: {diff:.2e}")


if __name__ == "__main__":
    command, src, dst = sys.argv[1:4]
    {"dump": dump, "build": build}[command](src, dst)
