import numpy as np

from PIL import Image

from backend.config import IMAGE_SIZE


def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32)

    image_array = image_array / 127.5 - 1.0

    image_array = np.expand_dims(image_array, axis=0)

    return image_array