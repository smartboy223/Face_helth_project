import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

# Model lives next to frontend: ../cnn_model/ (this file is in backend/)
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR.parent / "cnn_model"
MODEL_PATH = ASSETS_DIR / "improved_face_condition_model.keras"
CLASS_NAMES_PATH = ASSETS_DIR / "class_names.json"
IMAGE_SIZE = (224, 224)

_MODEL = None
_CLASS_NAMES = None


def normalize_label(label):
    if label == "exhausting":
        return "exhaustion"
    return label


def load_assets():
    global _MODEL, _CLASS_NAMES

    if _MODEL is None:
        quiet = os.environ.get("SFD_INFERENCE_QUIET", "").strip() in ("1", "true", "yes")
        if not quiet:
            print(
                "[inference] Loading model from .keras (not training). "
                "If this is the first analysis since starting the app, it can take 1–3+ minutes; "
                "later ones should be much faster when the app uses the inference worker.",
                file=sys.stderr,
                flush=True,
            )
        _MODEL = tf.keras.models.load_model(MODEL_PATH)
        if not quiet:
            print("[inference] Model ready.", file=sys.stderr, flush=True)

    if _CLASS_NAMES is None:
        raw_class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        _CLASS_NAMES = [normalize_label(label) for label in raw_class_names]

    return _MODEL, _CLASS_NAMES


def load_image(image_path):
    """Match training `load_image` in train_improved.py: raw RGB float [0,255].

    Do NOT call mobilenet_v2.preprocess_input here — the saved .keras model already
    contains augmentation + preprocess_input + MobileNetV2. Preprocessing twice
    destroys the input distribution and makes softmax scores look random.
    """
    image_bytes = tf.io.read_file(str(image_path))
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)
    return np.expand_dims(image.numpy(), axis=0)


def predict(image_path):
    model, class_names = load_assets()
    batch = load_image(image_path)
    probabilities = model.predict(batch, verbose=0)[0]

    scores = {}
    for idx, label in enumerate(class_names):
        scores[label] = float(probabilities[idx])

    primary_index = int(np.argmax(probabilities))
    primary_label = class_names[primary_index]
    confidence = float(probabilities[primary_index])

    return {
        "primary_condition": primary_label,
        "confidence": confidence,
        "scores": scores,
        "class_names": class_names,
    }


def main():
    if len(sys.argv) != 2:
        print(json.dumps({"error": "Usage: python inference.py <image_path>"}))
        return 1

    image_path = Path(sys.argv[1])
    if not image_path.exists():
        print(json.dumps({"error": f"Image not found: {image_path}"}))
        return 1

    try:
        result = predict(image_path)
        print(json.dumps(result))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
