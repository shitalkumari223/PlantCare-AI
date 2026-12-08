import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

load_dotenv(os.path.join(BASE_DIR, ".env"))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_model.keras"
)

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR, "models", "classes.txt"
)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

MAX_CONTENT_LENGTH = 10 * 1024 * 1024

IMAGE_SIZE = (224, 224)

PLANTNET_API_KEY = os.getenv("PLANTNET_API_KEY")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)