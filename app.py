import os
import uuid
import logging

from flask import (
    Flask,
    render_template,
    request,
    jsonify
)

from werkzeug.utils import secure_filename

from backend.config import (
    UPLOAD_FOLDER,
    ALLOWED_EXTENSIONS,
    MAX_CONTENT_LENGTH
)

from backend.plant_identification import identify_plant
from backend.prediction import predict_disease
from backend.disease_api import identify_disease
from backend.ai_explanation import generate_disease_explanation


# ==========================================
# FLASK APPLICATION
# ==========================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["JSON_SORT_KEYS"] = False


# ==========================================
# LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ==========================================
# CREATE UPLOAD FOLDER
# ==========================================

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# ALLOWED IMAGE EXTENSIONS
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================
# SAFE RESULT HANDLING
# ==========================================

def safe_result(result):

    if isinstance(result, dict):
        return result

    return {
        "success": False,
        "message": "Invalid API response"
    }


# ==========================================
# SAFE SERVICE EXECUTION
# ==========================================

def run_service(service_name, function, *args):

    try:

        logging.info("Starting %s...", service_name)

        result = function(*args)

        result = safe_result(result)

        if not result.get("success"):

            logging.warning(
                "%s failed: %s",
                service_name,
                result.get("message", "Unknown error")
            )

        return result

    except Exception as error:

        logging.exception(
            "%s encountered an error",
            service_name
        )

        return {
            "success": False,
            "message": str(error)
        }


# ==========================================
# FALLBACK ANALYSIS
# ==========================================

def build_fallback_analysis(
    plant_name,
    scientific_name,
    disease_name,
    confidence,
    prediction_status,
    prediction_source
):

    if prediction_status == "candidate":

        diagnosis_status = "candidate"

        status_message = (
            "A possible disease was detected. "
            "Further confirmation is recommended."
        )

    else:

        diagnosis_status = "uncertain"

        status_message = (
            "The disease could not be confirmed. "
            "Please upload a clearer image of the affected leaf."
        )

    if disease_name == "Uncertain Prediction":

        disease_name = "Uncertain Prediction"

    return {

        "plant_name": plant_name,

        "scientific_name": scientific_name,

        "disease_name": disease_name,

        "diagnosis_status": diagnosis_status,

        "status": status_message,

        "confidence": confidence,

        "prediction_source": prediction_source,

        "symptoms": [],

        "causes": [],

        "explanation": (
            "Automated disease classification was performed "
            "using the available prediction services. "
            "Detailed AI image analysis is currently unavailable."
        ),

        "treatment": [],

        "organic_treatment": [],

        "medicine_information": (
            "No medicine recommendation is available because "
            "the disease has not been independently confirmed."
        ),

        "prevention": [],

        "recovery": [],

        "recommendation": (
            "Upload a clear image showing the affected plant "
            "leaves. Consult an agricultural expert before "
            "applying any pesticide or medicine."
        ),

        "educational_note": (
            "This result is for educational purposes only. "
            "Please consult an agricultural expert for "
            "professional diagnosis and treatment."
        ),

        "ai_analysis_available": False

    }


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# ABOUT PAGE
# ==========================================

@app.route("/about")
def about():

    return render_template("about.html")


# ==========================================
# PLANT DISEASE PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    image_path = None

    try:

        # ----------------------------------
        # STEP 1: CHECK IMAGE
        # ----------------------------------

        if "image" not in request.files:

            return jsonify({
                "success": False,
                "message": "Please upload a plant image."
            }), 400

        file = request.files["image"]

        if file.filename == "":

            return jsonify({
                "success": False,
                "message": "No image selected."
            }), 400

        if not allowed_file(file.filename):

            return jsonify({
                "success": False,
                "message": "Only JPG, JPEG and PNG images are allowed."
            }), 400

        # ----------------------------------
        # STEP 2: SAVE IMAGE
        # ----------------------------------

        extension = secure_filename(
            file.filename
        ).rsplit(".", 1)[1].lower()

        filename = f"{uuid.uuid4().hex}.{extension}"

        image_path = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        file.save(image_path)

        logging.info(
            "Image uploaded successfully: %s",
            filename
        )

        # ==================================
        # STEP 3: PLANT IDENTIFICATION
        # ==================================

        plant_result = run_service(
            "Plant Identification",
            identify_plant,
            image_path
        )

        plant_name = "Unknown"
        scientific_name = "Unknown"

        if plant_result.get("success"):

            plant_name = plant_result.get(
                "plant_name",
                "Unknown"
            )

            scientific_name = plant_result.get(
                "scientific_name",
                "Unknown"
            )

        logging.info(
            "Plant identified: %s",
            plant_name
        )

        # ==================================
        # STEP 4: TENSORFLOW PREDICTION
        # ==================================

        model_result = run_service(
            "TensorFlow Disease Prediction",
            predict_disease,
            image_path
        )

        # ==================================
        # STEP 5: DISEASE API
        # ==================================

        disease_result = run_service(
            "Disease API",
            identify_disease,
            image_path
        )

        # ==================================
        # STEP 6: INITIALIZE PREDICTION
        # ==================================

        disease_name = "Uncertain Prediction"

        confidence = 0

        prediction_source = "No confirmed prediction"

        prediction_status = "uncertain"

        # ==================================
        # STEP 7: CHECK TENSORFLOW RESULT
        # ==================================

        if model_result.get("success"):

            try:

                model_confidence = float(
                    model_result.get("confidence", 0)
                )

            except (TypeError, ValueError):

                model_confidence = 0

            model_plant = str(
                model_result.get(
                    "plant_name",
                    "Unknown"
                )
            )

            model_disease = str(
                model_result.get(
                    "disease_name",
                    "Unknown"
                )
            )

            # Check plant name consistency

            plant_matches = (

                plant_name.lower() == "unknown"

                or plant_name.lower() in model_plant.lower()

                or model_plant.lower() in plant_name.lower()

            )

            if (

                model_confidence >= 65

                and not model_result.get("uncertain", True)

                and plant_matches

                and model_disease.lower() != "unknown"

            ):

                disease_name = model_disease

                confidence = model_confidence

                prediction_source = "TensorFlow Dataset Model"

                prediction_status = "candidate"

                logging.info(
                    "TensorFlow prediction: %s",
                    disease_name
                )

            else:

                logging.warning(
                    "TensorFlow result was not accepted as a confirmed candidate."
                )

        # ==================================
        # STEP 8: DISEASE API FALLBACK
        # ==================================

        if prediction_status == "uncertain":

            if disease_result.get("success"):

                try:

                    api_confidence = float(
                        disease_result.get(
                            "confidence",
                            0
                        )
                    )

                except (TypeError, ValueError):

                    api_confidence = 0

                api_disease = str(
                    disease_result.get(
                        "best_disease",
                        "Unknown"
                    )
                )

                if (

                    api_confidence >= 60

                    and api_disease.lower() != "unknown"

                ):

                    disease_name = api_disease

                    confidence = api_confidence

                    prediction_source = "Disease API"

                    prediction_status = "candidate"

                    logging.info(
                        "Disease API prediction: %s",
                        disease_name
                    )

        # ==================================
        # STEP 9: GEMINI AI ANALYSIS
        # ==================================

        logging.info(
            "Starting Gemini AI analysis..."
        )

        ai_result = run_service(
            "Gemini AI Analysis",
            generate_disease_explanation,
            image_path,
            plant_name,
            scientific_name,
            disease_name,
            confidence,
            prediction_source
        )

        # ==================================
        # STEP 10: CREATE FALLBACK ANALYSIS
        # ==================================

        analysis = build_fallback_analysis(

            plant_name,

            scientific_name,

            disease_name,

            confidence,

            prediction_status,

            prediction_source

        )

        ai_analysis_available = False

        # ==================================
        # STEP 11: USE GEMINI RESULT
        # ==================================

        if ai_result.get("success"):

            ai_analysis = ai_result.get("analysis")

            if isinstance(ai_analysis, dict):

                analysis.update(ai_analysis)

                ai_analysis_available = True

                analysis["ai_analysis_available"] = True

                logging.info(
                    "Gemini AI analysis completed successfully."
                )

            else:

                logging.warning(
                    "Gemini returned invalid analysis format. Using fallback."
                )

        else:

            logging.warning(
                "Gemini unavailable. Using fallback analysis."
            )

        # ==================================
        # STEP 12: FINAL RESPONSE
        # ==================================

        final_disease_name = analysis.get(
            "disease_name",
            disease_name
        )

        final_status = analysis.get(
            "diagnosis_status",
            prediction_status
        )

        logging.info(
            "Plant disease analysis completed."
        )

        return jsonify({

            "success": True,

            "plant": plant_result,

            "model": model_result,

            "disease_api": disease_result,

            "prediction": {

                "name": final_disease_name,

                "status": final_status,

                "confidence": confidence,

                "source": prediction_source

            },

            "analysis": analysis,

            "ai_analysis_available": ai_analysis_available,

            "message": (
                "Complete AI analysis generated successfully."
                if ai_analysis_available
                else "Basic prediction generated. Detailed AI analysis is temporarily unavailable."
            )

        }), 200

    # ======================================
    # STEP 13: ERROR HANDLING
    # ======================================

    except Exception as error:

        logging.exception(
            "PLANT DISEASE PREDICTION ERROR"
        )

        return jsonify({

            "success": False,

            "message": "Something went wrong during plant analysis.",

            "details": str(error)

        }), 500

    # ======================================
    # STEP 14: DELETE TEMPORARY IMAGE
    # ======================================

    finally:

        if image_path is not None and os.path.exists(image_path):

            try:

                os.remove(image_path)

                logging.info(
                    "Temporary image deleted."
                )

            except OSError:

                logging.exception(
                    "Unable to delete temporary image."
                )


# ==========================================
# FILE SIZE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "success": False,

        "message": "Image size must be below 10 MB."

    }), 413


# ==========================================
# GENERAL ERROR HANDLER
# ==========================================

@app.errorhandler(404)
def page_not_found(error):

    return jsonify({

        "success": False,

        "message": "Page not found."

    }), 404


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )