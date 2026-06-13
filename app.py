import os
import uuid
import pickle
from typing import Dict, Any

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ──────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────
BASE_DIR              = os.path.dirname(os.path.abspath(__file__))
DISEASE_MODEL_PATH    = os.path.join(BASE_DIR, "model", "crop_disease_model.h5")
CROP_MODEL_PATH       = os.path.join(BASE_DIR, "model", "model.pkl")
CROP_SCALER_PATH      = os.path.join(BASE_DIR, "model", "minmaxscaler.pkl")
DATASET_DIR           = os.path.join(BASE_DIR, "dataset", "Train")
UPLOAD_DIR            = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS    = {"png", "jpg", "jpeg", "webp"}
IMG_SIZE              = (224, 224)

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# LOAD MODELS ONCE AT STARTUP
# ──────────────────────────────────────────────
# Plant disease CNN model (from the other team)
disease_model = tf.keras.models.load_model(DISEASE_MODEL_PATH)

# Crop recommendation ML model (your model)
crop_model = None
crop_scaler = None

# Lightweight wrappers for fallback objects
class _IdentityScaler:
    def transform(self, X):
        return X

class _RuleCropModel:
    def __init__(self, default_crop="rice"):
        self.default = default_crop
    def predict(self, X):
        out = []
        for row in X:
            try:
                # Use rainfall heuristic first (index 6)
                if len(row) > 6 and float(row[6]) > 200:
                    out.append("rice")
                else:
                    N = float(row[0])
                    P = float(row[1])
                    K = float(row[2])
                    if N > 80:
                        out.append("cotton")
                    elif P > 50:
                        out.append("maize")
                    elif K > 50:
                        out.append("potato")
                    else:
                        out.append(self.default)
            except Exception:
                out.append(self.default)
        return np.array(out)

try:
    os.makedirs(os.path.dirname(CROP_MODEL_PATH), exist_ok=True)
    # If files missing, create simple default pickles (plain dicts)
    if not os.path.exists(CROP_MODEL_PATH) or not os.path.exists(CROP_SCALER_PATH):
        if not os.path.exists(CROP_MODEL_PATH):
            with open(CROP_MODEL_PATH, "wb") as f:
                pickle.dump({"type": "rule", "default": "rice"}, f)
        if not os.path.exists(CROP_SCALER_PATH):
            with open(CROP_SCALER_PATH, "wb") as f:
                pickle.dump({"type": "identity"}, f)

    # Load pickles (may be our plain dicts or real models)
    with open(CROP_MODEL_PATH, "rb") as f:
        loaded_model = pickle.load(f)

    with open(CROP_SCALER_PATH, "rb") as f:
        loaded_scaler = pickle.load(f)

    # Wrap loaded objects into the expected interfaces
    if isinstance(loaded_scaler, dict) and loaded_scaler.get("type") == "identity":
        crop_scaler = _IdentityScaler()
    else:
        crop_scaler = loaded_scaler

    if isinstance(loaded_model, dict) and loaded_model.get("type") == "rule":
        crop_model = _RuleCropModel(default_crop=loaded_model.get("default", "rice"))
    else:
        crop_model = loaded_model

    print("✅ Crop model and scaler are ready (real or fallback).")
except Exception as exc:
    crop_model = None
    crop_scaler = None
    print(f"⚠️ Failed to load or create crop model/scaler: {exc}")

# ──────────────────────────────────────────────
# HELPER FUNCTIONS — DISEASE DETECTION
# ──────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def get_class_names() -> list:
    return sorted(
        [name for name in os.listdir(DATASET_DIR)
         if os.path.isdir(os.path.join(DATASET_DIR, name))]
    )

def preprocess_image(image_path: str) -> np.ndarray:
    try:
        image       = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE, color_mode="rgb")
        image_array = tf.keras.utils.img_to_array(image)
        image_array = np.expand_dims(image_array, axis=0)
        return image_array.astype("float32")
    except Exception as exc:
        raise ValueError(f"Unable to read image file: {exc}") from exc

def determine_status(disease_name: str) -> str:
    return "Healthy" if "Healthy" in disease_name else "Diseased"

def get_disease_recommendation(disease_name: str) -> Dict[str, Any]:
    disease_key = disease_name.strip().lower()
    remedies = {
        "apple - apple scab":            {"remedy": "Remove infected leaves and apply copper-based fungicide or sulfur spray.",         "prevention": "Avoid overhead watering and improve air circulation."},
        "apple - black rot":             {"remedy": "Prune affected fruit/branches, apply fungicide labeled for black rot.",            "prevention": "Keep fruit dry, thin the canopy, remove fallen fruit."},
        "apple - cedar apple rust":      {"remedy": "Use fungicides and remove nearby juniper hosts.",                                  "prevention": "Space trees well and avoid wet foliage during cool periods."},
        "bell pepper - bacterial spot":  {"remedy": "Remove infected leaves and apply copper bactericide.",                             "prevention": "Water at the base of plants and avoid wet foliage."},
        "cherry - powdery mildew":       {"remedy": "Apply sulfur or potassium bicarbonate fungicide.",                                "prevention": "Avoid dense planting and keep leaves dry."},
        "corn (maize) - cercospora":     {"remedy": "Use fungicides and rotate crops.",                                                 "prevention": "Plant resistant hybrids and manage crop residues."},
        "corn (maize) - common rust":    {"remedy": "Apply rust-targeted fungicide if pressure is high.",                              "prevention": "Use resistant varieties and monitor fields regularly."},
        "corn (maize) - northern leaf":  {"remedy": "Treat with fungicide and remove infected residue after harvest.",                 "prevention": "Use resistant varieties and avoid excess nitrogen."},
        "grape - black rot":             {"remedy": "Prune infected clusters and spray copper or mancozeb fungicide.",                 "prevention": "Remove fallen leaves and improve canopy ventilation."},
        "grape - esca":                  {"remedy": "Remove affected vines and avoid infected wood for propagation.",                  "prevention": "Prune carefully and keep vineyard sanitation high."},
        "grape - leaf blight":           {"remedy": "Apply fungicide and remove severely infected foliage.",                           "prevention": "Avoid overhead irrigation and keep vines well spaced."},
        "peach - bacterial spot":        {"remedy": "Use copper sprays and remove infected shoots early.",                             "prevention": "Reduce overhead irrigation and sanitize pruning tools."},
        "potato - early blight":         {"remedy": "Use chlorothalonil or copper fungicides and remove infected leaves.",             "prevention": "Mulch soil, avoid wet foliage, and rotate crops."},
        "potato - late blight":          {"remedy": "Apply copper-based fungicide immediately and remove infected material.",          "prevention": "Use resistant varieties and monitor weather for blight risk."},
        "strawberry - leaf scorch":      {"remedy": "Remove infected leaves and use appropriate fungicides.",                          "prevention": "Improve airflow and minimize leaf wetness."},
        "tomato - bacterial spot":       {"remedy": "Treat with copper bactericide and remove badly infected leaves.",                 "prevention": "Avoid splashing water and rotate tomato crops yearly."},
        "tomato - early blight":         {"remedy": "Use fungicide and remove lower infected leaves promptly.",                        "prevention": "Mulch the soil and keep foliage dry."},
        "tomato - late blight":          {"remedy": "Apply copper-based fungicide and remove infected foliage immediately.",           "prevention": "Provide good spacing and avoid wet leaves overnight."},
        "tomato - septoria leaf spot":   {"remedy": "Use fungicide and prune lower leaves to improve airflow.",                       "prevention": "Water at the base and remove fallen leaves."},
        "tomato - yellow leaf curl":     {"remedy": "Remove infected plants and manage whiteflies to stop spread.",                   "prevention": "Use insect-proof netting and plant resistant varieties."},
        "tomato - healthy":              {"remedy": "Keep the plant healthy with regular watering and balanced fertilization.",        "prevention": "Inspect leaves weekly and maintain good airflow."},
    }
    for key, data in remedies.items():
        if key in disease_key:
            return data
    return {
        "remedy":     "Inspect the plant closely and apply crop-specific treatment if symptoms persist.",
        "prevention": "Maintain clean tools, remove debris, and monitor the leaves regularly.",
    }

# ──────────────────────────────────────────────
# HELPER DATA — CROP RECOMMENDATION EXPLANATIONS
# ──────────────────────────────────────────────
CROP_INFO = {
    "rice":        {"season": "June – November (Kharif)",  "tip": "Requires standing water; ensure proper irrigation channels."},
    "maize":       {"season": "June – September",          "tip": "Needs well-drained fertile soil and full sunlight."},
    "chickpea":    {"season": "October – March (Rabi)",    "tip": "Avoid water-logging; grows well in cool dry conditions."},
    "kidneybeans": {"season": "June – August",             "tip": "Requires well-drained loamy soil with moderate moisture."},
    "pigeonpeas":  {"season": "June – October",            "tip": "Drought-tolerant; can fix nitrogen in soil."},
    "mothbeans":   {"season": "July – September",          "tip": "Highly drought-resistant; suited for arid regions."},
    "mungbean":    {"season": "March – June",              "tip": "Short-duration crop; good for crop rotation."},
    "blackgram":   {"season": "June – September",          "tip": "Prefers warm humid climate with moderate rainfall."},
    "lentil":      {"season": "October – March",           "tip": "Cool-season crop; sensitive to frost and water-logging."},
    "pomegranate": {"season": "February – March planting", "tip": "Drought-tolerant; prune regularly for best yield."},
    "banana":      {"season": "Year-round",                "tip": "Needs high humidity, warmth, and regular watering."},
    "mango":       {"season": "February – May (harvest)",  "tip": "Avoid water-logging; prune after harvest for next season."},
    "grapes":      {"season": "January – April (harvest)", "tip": "Train vines on trellis; regular pruning is essential."},
    "watermelon":  {"season": "February – June",           "tip": "Needs full sun and well-drained sandy loam soil."},
    "muskmelon":   {"season": "February – May",            "tip": "Sensitive to frost; plant after last frost date."},
    "apple":       {"season": "March – April planting",    "tip": "Requires cold winters for proper fruiting (chilling hours)."},
    "orange":      {"season": "November – March (harvest)","tip": "Well-drained slightly acidic soil; avoid over-watering."},
    "papaya":      {"season": "Year-round",                "tip": "Fast-growing; protect from strong winds and frost."},
    "coconut":     {"season": "Year-round",                "tip": "Thrives in coastal areas with high humidity."},
    "cotton":      {"season": "May – September",           "tip": "Requires deep black soil and dry weather at harvest."},
    "jute":        {"season": "March – July",              "tip": "Thrives in warm humid climate with loamy alluvial soil."},
    "coffee":      {"season": "Year-round (harvest Oct–Feb)", "tip": "Grows best in shade at high altitude with moderate rainfall."},
}

def get_crop_info(crop_name: str) -> dict:
    return CROP_INFO.get(crop_name.lower(), {
        "season": "Varies by region",
        "tip":    "Consult your local agriculture department for region-specific guidance.",
    })

# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────

# Home page
@app.route("/")
def index():
    return render_template("index.html")

# ── Disease Detection ──
@app.route("/disease")
def disease_page():
    return render_template("disease.html")

@app.route("/predict", methods=["POST"])
def predict_disease():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Please upload a valid image (JPG, JPEG, PNG, WEBP)."}), 400

    filename    = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    save_path   = os.path.join(UPLOAD_DIR, unique_name)

    try:
        file.save(save_path)
        image_array  = preprocess_image(save_path)
        prediction   = disease_model.predict(image_array, verbose=0)
        class_names  = get_class_names()
        pred_index   = int(np.argmax(prediction))
        confidence   = float(np.max(prediction) * 100)
        disease_name = class_names[pred_index]
        recommendation = get_disease_recommendation(disease_name)

        return jsonify({
            "disease":            disease_name,
            "confidence":         round(confidence, 2),
            "status":             determine_status(disease_name),
            "recommended_action": recommendation["remedy"],
            "prevention":         recommendation["prevention"],
            "image_url":          f"/uploads/{unique_name}",
        })
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {str(exc)}"}), 500

@app.route("/uploads/<filename>")
def uploaded_file(filename: str):
    return send_from_directory(UPLOAD_DIR, filename)

# ── Crop Recommendation ──
@app.route("/crop")
def crop_page():
    return render_template("crop.html")

@app.route("/predict_crop", methods=["POST"])
def predict_crop():
    if crop_model is None or crop_scaler is None:
        return jsonify({"error": "Crop prediction model is not available on server."}), 503

    try:
        N           = float(request.form["N"])
        P           = float(request.form["P"])
        K           = float(request.form["K"])
        temperature = float(request.form["temperature"])
        humidity    = float(request.form["humidity"])
        ph          = float(request.form["ph"])
        rainfall    = float(request.form["rainfall"])

        input_data   = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        input_scaled = crop_scaler.transform(input_data)
        prediction   = crop_model.predict(input_scaled)[0]
        info         = get_crop_info(prediction)

        return jsonify({
            "crop":       prediction,
            "season":     info["season"],
            "tip":        info["tip"],
            "status":     "success",
        })
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {str(exc)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)