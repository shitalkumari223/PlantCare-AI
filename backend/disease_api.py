import os
import mimetypes
import requests

from backend.config import PLANTNET_API_KEY


API_URL = "https://my-api.plantnet.org/v2/diseases/identify"


def identify_disease(image_path):

    if not PLANTNET_API_KEY:

        return {
            "success": False,
            "message": "PlantNet API key missing"
        }

    try:

        mime_type = mimetypes.guess_type(image_path)[0]

        if mime_type not in ["image/jpeg", "image/png"]:

            return {
                "success": False,
                "message": "Invalid image format"
            }

        with open(image_path, "rb") as image:

            files = {
                "images": (
                    os.path.basename(image_path),
                    image,
                    mime_type
                )
            }

            data = {
                "organs": "auto"
            }

            params = {
                "api-key": PLANTNET_API_KEY,
                "lang": "en",
                "nb-results": 5
            }

            response = requests.post(
                API_URL,
                params=params,
                files=files,
                data=data,
                timeout=60
            )

        response.raise_for_status()

        result = response.json()

        results = result.get("results", [])

        if not results:

            return {
                "success": False,
                "message": "No disease found"
            }

        candidates = []

        for item in results:

            candidates.append({

                "disease_name": item.get(
                    "description",
                    item.get("name", "Unknown")
                ),

                "eppo_code": item.get("name", "Unknown"),

                "confidence": round(
                    item.get("score", 0) * 100,
                    2
                )

            })

        best = candidates[0]

        return {

            "success": True,

            "best_disease": best["disease_name"],

            "confidence": best["confidence"],

            "top_predictions": candidates

        }

    except requests.exceptions.RequestException as error:

        return {
            "success": False,
            "message": str(error)
        }

    except Exception as error:

        return {
            "success": False,
            "message": str(error)
        }