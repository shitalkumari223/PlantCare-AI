from google import genai

from backend.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL
)

print("Checking Gemini API...")

if not GEMINI_API_KEY:

    print("ERROR: Gemini API key missing")

else:

    try:

        client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        response = client.models.generate_content(

            model=GEMINI_MODEL,

            contents="Reply only: Gemini API is working!"

        )

        print("\nAPI STATUS: SUCCESS")

        print("MODEL:", GEMINI_MODEL)

        print("RESPONSE:", response.text)

    except Exception as error:

        print("\nAPI STATUS: FAILED")

        print("ERROR TYPE:", type(error).__name__)

        print("ERROR:", str(error))