"""AI Dog Breed Recognizer: Gradio web app.

Upload a photo and the app answers two questions:

1. Is there a dog in the photo?  A general ImageNet classifier (EfficientNetB0,
   118 dog classes) estimates the probability that the photo shows a dog.
   If it is too low, the app says the photo probably does not show a dog.
2. Which breed is it?  Our EfficientNetB3 model (transfer learning, 355 FCI
   breeds) returns the 3 most likely breeds with confidence, a short
   description of the top breed and a Wikipedia link. If the breed
   confidence is low, the app says it is a dog whose breed is uncertain
   (e.g. a mixed breed) and shows the most similar breeds.
"""

import csv
import json
import os

import gradio as gr
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "dog_breed_model_efficientnet.h5")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")
DESCRIPTIONS_PATH = os.path.join(BASE_DIR, "breed_descriptions_simple.csv")

# Both thresholds can be overridden without code changes, e.g.
# PowerShell: $env:DOG_THRESHOLD="0.6"; py -3.13 app.py
# Minimum probability (sum over ImageNet dog classes) to treat the photo as a dog.
DOG_THRESHOLD = float(os.environ.get("DOG_THRESHOLD", "0.5"))
# Below this top-1 breed probability the breed is reported as uncertain
# (the dog is still recognized as a dog, the top-3 are shown as similar breeds).
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.5"))
TOP_K = 3

# ImageNet-1k class indices 151 (Chihuahua) .. 268 (Mexican hairless) are dog breeds.
IMAGENET_DOG_CLASSES = slice(151, 269)


def load_class_names(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_descriptions(path):
    descriptions = {}
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                descriptions[row["breed"]] = row
    except FileNotFoundError:
        print(f"Warning: {path} not found. Breed descriptions will not be shown.")
    return descriptions


print("Loading AI models (this might take a few seconds)...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
classes = load_class_names(CLASS_NAMES_PATH)
breed_info = load_descriptions(DESCRIPTIONS_PATH)

num_outputs = model.output_shape[-1]
if num_outputs != len(classes):
    raise ValueError(
        f"Model has {num_outputs} outputs but {CLASS_NAMES_PATH} lists {len(classes)} classes."
    )

# General-purpose dog detector. Weights (~20 MB) are downloaded on the first run
# and cached in ~/.keras/models.
dog_detector = tf.keras.applications.EfficientNetB0(weights="imagenet")

# Input sizes are read from the models (300x300 breed model, 224x224 detector).
IMG_SIZE = model.input_shape[1:3]
DETECTOR_SIZE = dog_detector.input_shape[1:3]


def display_name(breed):
    return breed_info.get(breed, {}).get("display_name", breed)


def preprocess(img, size):
    # Both models have EfficientNet's rescaling/normalization built in,
    # so they expect raw RGB pixel values in the 0-255 range.
    height, width = size
    img = img.convert("RGB").resize((width, height))
    array = tf.keras.utils.img_to_array(img)
    return np.expand_dims(array, axis=0)


def detect_dog(img):
    """Returns (probability that the photo shows a dog, ImageNet top-1 label)."""
    predictions = dog_detector.predict(preprocess(img, DETECTOR_SIZE), verbose=0)
    dog_probability = float(predictions[0, IMAGENET_DOG_CLASSES].sum())
    try:
        top_label = tf.keras.applications.imagenet_utils.decode_predictions(predictions, top=1)
        top_label = top_label[0][0][1].replace("_", " ")
    except Exception:  # class index file could not be downloaded
        top_label = None
    return dog_probability, top_label


def breed_markdown(breed, confidence):
    info = breed_info.get(breed)
    name = display_name(breed)
    if not info:
        return f"**{name}** ({confidence:.0%})\n\nNo description available for this breed yet."
    return (
        f"**{name}** ({confidence:.0%})\n\n"
        f"{info['description']}\n\n"
        f"[More about this breed on Wikipedia]({info['wikipedia_search']})"
    )


def predict_dog_breed(img):
    if img is None:
        return None, "Please upload an image."

    dog_probability, imagenet_label = detect_dog(img)
    if dog_probability < DOG_THRESHOLD:
        seen = f" It looks more like: **{imagenet_label}**." if imagenet_label else ""
        message = (
            "### Probably no dog in this photo\n\n"
            f"Dog detector: {dog_probability:.0%} (required: {DOG_THRESHOLD:.0%}).{seen}\n\n"
            "Please upload a clear photo of a dog."
        )
        return "No dog detected", message

    predictions = model.predict(preprocess(img, IMG_SIZE), verbose=0)[0]
    top_idx = np.argsort(predictions)[-TOP_K:][::-1]
    top_confidence = float(predictions[top_idx[0]])
    result = {display_name(classes[i]): float(predictions[i]) for i in top_idx}

    if top_confidence < CONFIDENCE_THRESHOLD:
        similar = "\n".join(
            f"- [{display_name(classes[i])}]({breed_info.get(classes[i], {}).get('wikipedia_search', '')}) "
            f"({float(predictions[i]):.0%})"
            for i in top_idx
        )
        message = (
            "### Dog detected, but the breed is uncertain\n\n"
            f"The breed model is not confident enough (best match: {top_confidence:.0%}, "
            f"required: {CONFIDENCE_THRESHOLD:.0%}). It may be a mixed-breed dog, a breed "
            "outside the 355 known breeds, or the photo may be unclear.\n\n"
            f"Most similar breeds:\n\n{similar}"
        )
        return result, message

    message = "### Recognized breed\n\n" + breed_markdown(classes[top_idx[0]], top_confidence)
    return result, message


interface = gr.Interface(
    fn=predict_dog_breed,
    inputs=gr.Image(type="pil", label="Upload a Dog Photo"),
    outputs=[
        gr.Label(num_top_classes=TOP_K, label=f"Top {TOP_K} predictions"),
        gr.Markdown(label="Breed Information"),
    ],
    title="AI Dog Breed Recognizer",
    description=(
        f"Upload a photo and the AI model (EfficientNet, {len(classes)} breeds) will show "
        f"the {TOP_K} most likely breeds, a short description and a Wikipedia link."
    ),
    flagging_mode="never",
    clear_btn="Clear",
    submit_btn="Predict Breed",
)

if __name__ == "__main__":
    print("Starting the web application...")
    interface.launch()
