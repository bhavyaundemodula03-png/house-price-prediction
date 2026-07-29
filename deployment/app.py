from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/house_price_model.pkl")

@app.route('/')
def home():
    return "House Price Prediction API is Running"

@app.route('/predict', methods=['POST'])
def predict():

    data = request.get_json()

    features = np.array([[
        data["Area"],
        data["Bedrooms"],
        data["Bathrooms"],
        data["Parking"],
        data["Age"],
        data["Neighborhood_Quality"],
        data["Lot_Size"]
    ]])

    prediction = model.predict(features)

    return jsonify({
        "Predicted House Price": float(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)