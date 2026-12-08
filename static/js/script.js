const imageInput = document.getElementById("imageInput");

const uploadArea = document.getElementById("uploadArea");

const preview = document.getElementById("preview");

const predictButton = document.getElementById("predictButton");

const removeButton = document.getElementById("removeButton");

const loading = document.getElementById("loading");

const resultSection = document.getElementById("resultSection");


let selectedFile = null;


// Upload area click
uploadArea.addEventListener("click", function () {

    imageInput.click();

});


// Image selection
imageInput.addEventListener("change", function () {

    const file = imageInput.files[0];

    if (!file) return;

    if (!["image/jpeg", "image/png"].includes(file.type)) {

        alert("Only JPG and PNG images are allowed.");

        imageInput.value = "";

        return;

    }

    selectedFile = file;

    preview.src = URL.createObjectURL(file);

    preview.style.display = "block";

    removeButton.classList.remove("hidden");

    predictButton.disabled = false;

    resultSection.classList.add("hidden");

});


// Remove image
removeButton.addEventListener("click", function () {

    selectedFile = null;

    imageInput.value = "";

    preview.src = "";

    preview.style.display = "none";

    removeButton.classList.add("hidden");

    predictButton.disabled = true;

    resultSection.classList.add("hidden");

});


// Display list
function showList(elementId, items) {

    const element = document.getElementById(elementId);

    element.innerHTML = "";

    if (!Array.isArray(items) || items.length === 0) {

        const li = document.createElement("li");

        li.textContent = "No information available.";

        element.appendChild(li);

        return;

    }

    items.forEach(function (item) {

        const li = document.createElement("li");

        li.textContent = item;

        element.appendChild(li);

    });

}


// Display text safely
function showText(elementId, value) {

    document.getElementById(elementId).textContent =
        value || "Not available";

}


// Prediction
predictButton.addEventListener("click", async function () {

    if (!selectedFile) {

        alert("Please select an image.");

        return;

    }

    const formData = new FormData();

    formData.append("image", selectedFile);

    predictButton.disabled = true;

    loading.classList.remove("hidden");

    resultSection.classList.add("hidden");

    try {

        const response = await fetch("/predict", {

            method: "POST",

            body: formData

        });

        const result = await response.json();

        if (!response.ok || !result.success) {

            throw new Error(
                result.message || "Prediction failed"
            );

        }

        const analysis = result.analysis || {};

        showText(
            "plantName",
            analysis.plant_name || result.plant?.plant_name
        );

        showText(
            "scientificName",
            analysis.scientific_name || result.plant?.scientific_name
        );

        showText(
            "diseaseName",
            analysis.disease_name
        );

        showText(
            "diagnosisStatus",
            analysis.diagnosis_status
        );

        showText(
            "confidenceLevel",
            analysis.confidence_level
        );

        showText(
            "severity",
            analysis.severity
        );

        showText(
            "explanation",
            analysis.disease_explanation
        );

        showList(
            "symptoms",
            analysis.visible_symptoms
        );

        showList(
            "causes",
            analysis.possible_causes
        );

        showList(
            "treatment",
            analysis.treatment
        );

        showList(
            "organicTreatment",
            analysis.organic_treatment
        );

        showList(
            "medicine",
            analysis.medicine_information
        );

        showList(
            "prevention",
            analysis.prevention
        );

        showList(
            "recovery",
            analysis.recovery_tips
        );

        showList(
            "observations",
            analysis.additional_observations
        );

        showText(
            "expertAdvice",
            analysis.expert_advice
        );

        resultSection.classList.remove("hidden");

        resultSection.scrollIntoView({
            behavior: "smooth"
        });

    }

    catch (error) {

        alert(error.message);

    }

    finally {

        loading.classList.add("hidden");

        predictButton.disabled = !selectedFile;

    }

});