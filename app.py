from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))

# IMPORTANT:
# replace these names with your real feature columns (same order as training)
FEATURE_NAMES = [
    'Area',
    'Perimeter',
    'Major_Axis_Length',
    'Minor_Axis_Length',
    'Convex_Area',
    'Equiv_Diameter',
    'Eccentricity',
    'Solidity',
    'Extent',
    'Roundness',
    'Aspect_Ration',
    'Compactness'
]


@app.route("/")
def home():
    return render_template("index.html", features=FEATURE_NAMES)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.json
        inputs = []
        for f in FEATURE_NAMES:
            inputs.append(float(data[f]))

        final_input = np.array(inputs).reshape(1, -1)
        final_input = scaler.transform(final_input)
        prediction = model.predict(final_input)

        return jsonify({
            "success": True,
            "prediction": str(prediction[0]),
            "features": data
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400

@app.route("/predict", methods=["POST"])
def predict():

    inputs = []
    for f in FEATURE_NAMES:
        inputs.append(float(request.form[f]))

    final_input = np.array(inputs).reshape(1, -1)

    final_input = scaler.transform(final_input)

    prediction = model.predict(final_input)

    return render_template(
        "predict.html",
        prediction_text=f"Prediction : {prediction[0]}"
    )

if __name__ == "__main__":
    app.run(debug=True)
