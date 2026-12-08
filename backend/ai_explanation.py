import os
import json
import logging

from google import genai
from google.genai import types
from PIL import Image

from backend.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL
)


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(level=logging.INFO)


# ==========================================
# GEMINI CLIENT
# ==========================================

def create_gemini_client():

    return genai.Client(
        api_key=GEMINI_API_KEY,

        http_options=types.HttpOptions(

            timeout=120000,

            retry_options=types.HttpRetryOptions(

                attempts=6,
                initial_delay=2,
                max_delay=30,
                exp_base=2,
                jitter=1,

                http_status_codes=[
                    408,
                    429,
                    500,
                    502,
                    503,
                    504
                ]
            )
        )
    )


# ==========================================
# AI DISEASE EXPLANATION
# ==========================================

def generate_disease_explanation(
    image_path,
    plant_name,
    scientific_name,
    disease_name,
    confidence,
    prediction_source
):

    # ======================================
    # STEP 1: CHECK API KEY
    # ======================================

    if not GEMINI_API_KEY:

        return {
            "success": False,
            "message": "Gemini API key missing. Check your .env file."
        }

    # ======================================
    # STEP 2: CHECK MODEL
    # ======================================

    if not GEMINI_MODEL:

        return {
            "success": False,
            "message": "Gemini model name missing."
        }

    try:

        # ==================================
        # STEP 3: CHECK IMAGE
        # ==================================

        if not os.path.exists(image_path):

            return {
                "success": False,
                "message": "Uploaded image not found."
            }

        # ==================================
        # STEP 4: CREATE CLIENT
        # ==================================

        client = create_gemini_client()

        logging.info("Gemini API initialized successfully.")

        # ==================================
        # STEP 5: OPEN IMAGE
        # ==================================

        with Image.open(image_path) as image:

            image.load()

            if image.format not in ["JPEG", "PNG"]:

                return {
                    "success": False,
                    "message": "Only JPG, JPEG and PNG images are supported."
                }

            # ==================================
            # STEP 6: CREATE PROMPT
            # ==================================

            prompt = f"""

You are an expert agricultural plant health assistant.

Analyse the uploaded plant image carefully.

AVAILABLE INFORMATION:

PlantNet Identification:
{plant_name}

Scientific Name:
{scientific_name}

TensorFlow Dataset Prediction:
{disease_name}

Dataset Confidence:
{confidence}%

Prediction Source:
{prediction_source}


IMPORTANT INSTRUCTIONS:

1. Analyse the actual uploaded image.

2. Identify the plant name and scientific name
   whenever reliable.

3. Examine leaves, stems and visible plant parts.

4. Identify visible disease symptoms.

5. Determine whether the plant appears healthy
   or shows signs of disease.

6. Cross-check TensorFlow prediction with
   the actual image.

7. Never blindly trust the dataset prediction.

8. If the dataset prediction conflicts with
   visual evidence, explain the uncertainty.

9. Identify a possible disease only when
   sufficient visual evidence exists.

10. Explain possible disease causes.

11. Explain the disease in simple language.

12. Provide practical treatment methods.

13. Include organic treatment options.

14. Provide medicine information only when
    recommendations are reliable.

15. Never invent medicine names or chemical dosages.

16. Explain prevention methods.

17. Explain recovery and plant-care steps.

18. If the image is unclear, return uncertain diagnosis.

19. If the image does not contain a plant,
    return not_a_plant.

20. Never present an AI diagnosis as a confirmed
    laboratory diagnosis.

21. Do not assume every brown or yellow leaf
    is caused by a disease.

22. Clearly mention uncertainty whenever necessary.


RETURN ONLY VALID JSON.

Use this exact structure:

{{
    "plant_name": "",
    "scientific_name": "",
    "disease_name": "",
    "diagnosis_status": "uncertain",
    "confidence_level": "low",
    "visible_symptoms": [],
    "possible_causes": [],
    "disease_explanation": "",
    "severity": "unknown",
    "treatment": [],
    "organic_treatment": [],
    "medicine_information": [],
    "prevention": [],
    "recovery_tips": [],
    "additional_observations": [],
    "expert_advice": ""
}}


ALLOWED diagnosis_status:

possible
uncertain
healthy
not_a_plant


ALLOWED confidence_level:

low
medium
high


ALLOWED severity:

low
medium
high
unknown


If disease cannot be identified reliably:

"disease_name": "Uncertain Prediction"

"diagnosis_status": "uncertain"


If the plant is healthy:

"diagnosis_status": "healthy"


All list fields must contain JSON arrays.

Do not return Markdown.

Do not return explanations outside JSON.

Return valid JSON only.

"""

            # ==================================
            # STEP 7: CALL GEMINI
            # ==================================

            logging.info("Sending plant image to Gemini...")

            response = client.models.generate_content(

                model=GEMINI_MODEL,

                contents=[
                    prompt,
                    image
                ],

                config=types.GenerateContentConfig(

                    response_mime_type="application/json",

                    temperature=0.2

                )
            )

            # ==================================
            # STEP 8: GET RESPONSE
            # ==================================

            ai_text = response.text

            if not ai_text:

                return {
                    "success": False,
                    "message": "Gemini returned an empty response."
                }

            ai_text = ai_text.strip()

            logging.info("Gemini response received successfully.")

        # ==================================
        # STEP 9: PARSE JSON
        # ==================================

        ai_result = json.loads(ai_text)

        if not isinstance(ai_result, dict):

            return {
                "success": False,
                "message": "Invalid JSON response structure."
            }

        # ==================================
        # STEP 10: DEFAULT VALUES
        # ==================================

        default_values = {

            "plant_name": plant_name,

            "scientific_name": scientific_name,

            "disease_name": "Uncertain Prediction",

            "diagnosis_status": "uncertain",

            "confidence_level": "low",

            "visible_symptoms": [],

            "possible_causes": [],

            "disease_explanation": "",

            "severity": "unknown",

            "treatment": [],

            "organic_treatment": [],

            "medicine_information": [],

            "prevention": [],

            "recovery_tips": [],

            "additional_observations": [],

            "expert_advice": ""

        }

        for key, default_value in default_values.items():

            if key not in ai_result or ai_result[key] is None:

                ai_result[key] = default_value

        # ==================================
        # STEP 11: VALIDATE LIST FIELDS
        # ==================================

        list_fields = [

            "visible_symptoms",
            "possible_causes",
            "treatment",
            "organic_treatment",
            "medicine_information",
            "prevention",
            "recovery_tips",
            "additional_observations"

        ]

        for field in list_fields:

            if not isinstance(ai_result[field], list):

                ai_result[field] = []

        # ==================================
        # STEP 12: VALIDATE STATUS
        # ==================================

        allowed_status = [

            "possible",
            "uncertain",
            "healthy",
            "not_a_plant"

        ]

        if ai_result["diagnosis_status"] not in allowed_status:

            ai_result["diagnosis_status"] = "uncertain"

            ai_result["disease_name"] = "Uncertain Prediction"

        # ==================================
        # STEP 13: VALIDATE CONFIDENCE
        # ==================================

        allowed_confidence = [
            "low",
            "medium",
            "high"
        ]

        if ai_result["confidence_level"] not in allowed_confidence:

            ai_result["confidence_level"] = "low"

        # ==================================
        # STEP 14: VALIDATE SEVERITY
        # ==================================

        allowed_severity = [
            "low",
            "medium",
            "high",
            "unknown"
        ]

        if ai_result["severity"] not in allowed_severity:

            ai_result["severity"] = "unknown"

        # ==================================
        # STEP 15: SUCCESS
        # ==================================

        logging.info(
            "Plant disease analysis completed successfully."
        )

        return {

            "success": True,

            "analysis": ai_result

        }

    # ======================================
    # JSON ERROR
    # ======================================

    except json.JSONDecodeError as error:

        logging.exception("Gemini JSON parsing failed.")

        return {

            "success": False,

            "message": f"Invalid JSON response: {str(error)}"

        }

    # ======================================
    # OTHER ERRORS
    # ======================================

    except Exception as error:

        logging.exception("Gemini API analysis failed.")

        error_message = str(error)

        if "503" in error_message:

            error_message = (
                "Gemini server is temporarily busy. "
                "Please try again later."
            )

        elif "429" in error_message:

            error_message = (
                "Gemini API rate limit reached. "
                "Please try again later."
            )

        return {

            "success": False,

            "message": (
                f"{type(error).__name__}: {error_message}"
            )

        }