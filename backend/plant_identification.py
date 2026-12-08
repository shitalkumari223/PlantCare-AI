import os
import requests
import mimetypes

from backend.config import PLANTNET_API_KEY


API_URL = "https://my-api.plantnet.org/v2/identify/all"


def identify_plant(image_path):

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
                "message": "Unsupported image format"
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

        candidates = []

        for item in result.get("results", []):

            species = item.get("species", {})

            scientific_name = species.get(
                "scientificNameWithoutAuthor",
                "Unknown"
            )

            common_names = species.get(
                "commonNames", []
            )

            candidates.append({

                "plant_name": (
                    common_names[0]
                    if common_names
                    else scientific_name
                ),

                "scientific_name": scientific_name,

                "confidence": round(
                    item.get("score", 0) * 100,
                    2
                )

            })

        if not candidates:

            return {
                "success": False,
                "message": "Plant not identified"
            }

        best = candidates[0]

        return {

            "success": True,

            "plant_name": best["plant_name"],

            "scientific_name": best["scientific_name"],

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