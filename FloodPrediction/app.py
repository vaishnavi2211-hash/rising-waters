from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load Model and Scaler
model = joblib.load("model/flood_model.pkl")
sc = joblib.load("model/transform.save")

FEATURE_COLUMNS = [
    "Temp",
    "Humidity",
    "Cloud Cover",
    "ANNUAL",
    "Jan-Feb",
    "Mar-May",
    "Jun-Sep",
    "Oct-Dec",
    "avgjune",
    "sub",
]


def assess_flood_risk(inputs):
    """Combine ML probability with rule-based scoring for realistic flood warnings."""
    features = np.array([[inputs[col] for col in FEATURE_COLUMNS]], dtype=float)
    features_scaled = sc.transform(features)

    ml_proba = float(model.predict_proba(features_scaled)[0][1])
    ml_prediction = bool(model.predict(features_scaled)[0] == 1)

    score = 0.0

    if inputs["ANNUAL"] >= 3200:
        score += 2.0
    elif inputs["ANNUAL"] >= 2800:
        score += 1.0

    if inputs["Jun-Sep"] >= 2400:
        score += 2.0
    elif inputs["Jun-Sep"] >= 2100:
        score += 1.0

    if inputs["sub"] >= 550:
        score += 2.0
    elif inputs["sub"] >= 400:
        score += 1.0

    if inputs["Humidity"] >= 85:
        score += 1.5
    elif inputs["Humidity"] >= 75:
        score += 0.5

    if inputs["Cloud Cover"] >= 75:
        score += 1.0
    elif inputs["Cloud Cover"] >= 55:
        score += 0.5

    if inputs["avgjune"] >= 300:
        score += 1.0

    if inputs["ANNUAL"] <= 1400 and inputs["Jun-Sep"] <= 1000:
        score -= 2.0

    rule_prediction = score >= 4.0
    combined_score = (ml_proba * 0.55) + (min(max(score, 0.0), 8.0) / 8.0 * 0.45)
    combined_score = max(0.0, min(1.0, combined_score))
    is_flood = bool(rule_prediction or ml_prediction or combined_score >= 0.52)

    risk_level = "Critical (High Risk)" if combined_score >= 0.75 else "Elevated (Moderate Risk)" if is_flood else "Baseline (Low Risk)"

    return {
        "is_flood": is_flood,
        "risk_percent": round(combined_score * 100, 1),
        "risk_level": risk_level,
        "ml_confidence": round(ml_proba * 100, 1),
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    inputs = {
        "Temp": float(request.form["Temp"]),
        "Humidity": float(request.form["Humidity"]),
        "Cloud Cover": float(request.form["Cloud Cover"]),
        "ANNUAL": float(request.form["ANNUAL"]),
        "Jan-Feb": float(request.form["Jan-Feb"]),
        "Mar-May": float(request.form["Mar-May"]),
        "Jun-Sep": float(request.form["Jun-Sep"]),
        "Oct-Dec": float(request.form["Oct-Dec"]),
        "avgjune": float(request.form["avgjune"]),
        "sub": float(request.form["sub"]),
    }

    result = assess_flood_risk(inputs)

    if request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json:
        return {
            "prediction": "Flood is Predicted" if result["is_flood"] else "No Flood Predicted",
            "risk_percent": result["risk_percent"],
            "risk_level": result["risk_level"],
            "ml_confidence": result["ml_confidence"],
        }

    return render_template(
        "result.html",
        is_flood=result["is_flood"],
        inputs=inputs,
        risk_percent=result["risk_percent"],
        risk_level=result["risk_level"],
    )


if __name__ == "__main__":
    app.run(debug=True)
