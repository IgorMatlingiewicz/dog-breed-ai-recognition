"""Quick check of the model without the web UI.

Runs the same predict function as app.py on image files and prints the result.

Usage:
    py -3.13 test_predict.py photo1.jpg photo2.png
    py -3.13 test_predict.py folder_with_photos/
"""

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from PIL import Image

import app

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(args):
    for arg in args:
        if os.path.isdir(arg):
            for name in sorted(os.listdir(arg)):
                if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                    yield os.path.join(arg, name)
        else:
            yield arg


def main(args):
    if not args:
        print(__doc__)
        return 1

    for path in collect_images(args):
        with Image.open(path) as img:
            label, description = app.predict_dog_breed(img)

        print("=" * 70)
        print(os.path.basename(path))
        if isinstance(label, dict):
            for breed, confidence in label.items():
                print(f"  {confidence:6.1%}  {breed}")
        else:
            print(f"  -> {label}")
        print()
        print("  " + description.replace("\n", "\n  "))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
