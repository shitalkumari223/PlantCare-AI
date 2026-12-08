import os
import numpy as np
import tensorflow as tf

from backend.config import (
    MODEL_PATH,
    CLASS_NAMES_PATH
)

from backend.preprocessing import preprocess_image


model = None
class_names = []


def load_model():

    global model
    global class_names

    if model is None:

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Trained model not found.")

        model = tf.keras.models.load_model(MODEL_PATH)

    if not class_names:

        if not os.path.exists(CLASS_NAMES_PATH):
            raise FileNotFoundError("Classes file not found.")

        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
            class_names = [
                line.strip()
                for line in file
                if line.strip()
            ]


def predict_disease(image_path):

    load_model()

    image = preprocess_image(image_path)

    predictions = model.predict(image, verbose=0)[0]

    top_indices = np.argsort(predictions)[::-1][:3]

    top_predictions = []

    for index in top_indices:

        label = class_names[index]

        confidence = float(predictions[index]) * 100

        parts = label.split("___", 1)

        plant_name = parts[0].replace("_", " ")

        disease_name = (
            parts[1].replace("_", " ")
            if len(parts) > 1
            else "Unknown"
        )

        top_predictions.append({
            "plant_name": plant_name,
            "disease_name": disease_name,
            "confidence": round(confidence, 2)
        })

    best = top_predictions[0]

    second_confidence = (
        top_predictions[1]["confidence"]
        if len(top_predictions) > 1
        else 0
    )

    confidence = best["confidence"]

    # Low confidence or close competing predictions
    # should not be presented as a confirmed diagnosis.
    uncertain = (
        confidence < 65
        or confidence - second_confidence < 10
    )

    return {
        "success": True,
        "plant_name": best["plant_name"],
        "disease_name": best["disease_name"],
        "confidence": confidence,
        "uncertain": uncertain,
        "top_predictions": top_predictions
    }