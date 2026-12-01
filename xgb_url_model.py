# xgb_url_model.py

from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load trained XGBoost model
model = joblib.load("xgb_url_model.pkl")

print("Model loaded successfully")
print("Model expects features:", model.n_features_in_)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = data.get("features")

    if not features:
        return jsonify({"error": "No features provided"}), 400

    # Convert features to numpy
    X = np.array([features])

    print("Received Features:", features)

    # Prediction
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0].tolist()

    print("Prediction:", prediction)
    print("Probabilities:", probabilities)

    return jsonify({
        "prediction": int(prediction),
        "probabilities": probabilities
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)