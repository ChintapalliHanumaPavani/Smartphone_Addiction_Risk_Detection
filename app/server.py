from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "addiction_model.h5")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

print("Loading model and scaler...")
model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
print("✅ Model loaded.")

CLASS_LABELS = {
    0: "Low Risk",
    1: "Medium Risk",
    2: "High Risk"
}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json() if request.is_json else request.form

        # ---- INPUTS FROM FORM ----
        daily = float(data.get("daily") or 0)     # Daily screen time
        social = float(data.get("social") or 0)   # Social/entertainment
        edu = float(data.get("education") or 0)   # Study/work
        gaming = float(data.get("gaming") or 0)   # Gaming
        checks = float(data.get("checks") or 0)   # Unlocks per day
        night = float(data.get("night") or 0)     # Night-time usage (hrs before sleep)
        urge = (data.get("urge") or "normal").lower()  # normal / slight / strong

        # ---- VECTOR FOR MODEL (order must match train_model.py) ----
        # [Daily_Usage_Hours, Time_on_Social_Media, Time_on_Gaming,
        #  Time_on_Education, Phone_Checks_Per_Day, Screen_Time_Before_Bed]
        X = np.array([[daily, social, gaming, edu, checks, night]])

        # Align with scaler
        if X.shape[1] != scaler.n_features_in_:
            expected = scaler.n_features_in_
            if X.shape[1] < expected:
                X = np.pad(X, ((0, 0), (0, expected - X.shape[1])), mode="constant")
            else:
                X = X[:, :expected]

        X_scaled = scaler.transform(X)
        probs = model.predict(X_scaled, verbose=0)[0]
        pred_class = int(np.argmax(probs))
        confidence = float(np.max(probs))

        # ---- RULE LAYER (LOW / MED / HIGH) ----
        high_signals = 0
        low_signals = 0

        # High-risk signals (very strong patterns)
        if daily >= 8:
            high_signals += 1
        if (social + gaming) >= 5:
            high_signals += 1
        if checks >= 150:
            high_signals += 1
        if night >= 1.5:
            high_signals += 1
        if urge == "strong":
            high_signals += 1

        # Low-risk signals (healthy patterns)
        if daily <= 3:
            low_signals += 1
        if (social + gaming) <= 2:
            low_signals += 1
        if checks <= 40:
            low_signals += 1
        if night == 0:
            low_signals += 1
        if urge == "normal":
            low_signals += 1

        rule_class = None
        # Require 4/5 signals for High or Low so Medium has space
        if high_signals >= 4:
            rule_class = 2   # High Risk
        elif low_signals >= 4:
            rule_class = 0   # Low Risk
        # Otherwise keep model's prediction (often Medium)

        if rule_class is not None:
            pred_class = rule_class
            confidence = max(confidence, 0.9)

        response = {
            "class_index": pred_class,
            "class_label": CLASS_LABELS.get(pred_class, "Unknown"),
            "confidence": round(confidence * 100, 2)
        }
        return jsonify(response)

    except Exception as e:
        print("Prediction error:", e)
        return jsonify({"error": f"Prediction failed: {e}"}), 400

if __name__ == "__main__":
    print("Starting Flask server on http://127.0.0.1:5000 ...")
    app.run(debug=True, host="127.0.0.1", port=5000)
