# backend/app.py
# backend/app.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import os

# relative imports inside package (works when running as module)
from .utils.api_helpers import get_weather
from .utils.model_loader import load_models

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Load models once (model files must exist in backend/models)
clf, reg, scaler = load_models()

DEFAULT_MOISTURE = 0.0

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Smart Fertilizer API running"}), 200

@app.route("/weather", methods=["GET"])
def weather():
    lat = request.args.get("lat")
    lon = request.args.get("lon")
    if not lat or not lon:
        return jsonify({"error": "lat & lon required"}), 400
    temp, humidity = get_weather(lat, lon)
    if temp is None:
        return jsonify({"error": "Could not fetch weather"}), 500
    return jsonify({"temp": float(temp), "humidity": int(humidity)}), 200

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json() or {}
    try:
        # Accept flexible key names from frontend
        N = float(data.get("N", data.get("nitrogen", 0.0)))
        P = float(data.get("P", data.get("phosphorous", 0.0)))
        K = float(data.get("K", data.get("potassium", 0.0)))
        moisture = float(data.get("moisture", DEFAULT_MOISTURE))

        temp = data.get("temperature", None)
        humidity = data.get("humidity", None)
        lat = data.get("lat", None)
        lon = data.get("lon", None)

        # If frontend didn't pass temp/humidity, fetch with lat/lon
        if (temp is None or humidity is None) and lat and lon:
            temp, humidity = get_weather(lat, lon)

        if temp is None or humidity is None:
            return jsonify({"error": "Temperature or humidity missing and could not be fetched"}), 400

        # Build feature vector - must match your training order
        # I use order: [temp, humidity, moisture, N, P, K]
        features = np.array([[float(temp), float(humidity), float(moisture), float(N), float(P), float(K)]])

        scaled = scaler.transform(features)

        fertilizer_label = clf.predict(scaled)[0]
        quantity = reg.predict(scaled)[0]

        return jsonify({
            "fertilizer": str(fertilizer_label),
            "quantity": float(round(float(quantity), 2)),
            "temp": float(temp),
            "humidity": int(humidity)
        }), 200

    except Exception as e:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

if __name__ == "__main__":
    # run with python -m backend.app from project root
    app.run(host="127.0.0.1", port=5000, debug=True)
