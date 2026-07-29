from flask import Flask, request, render_template_string
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/house_price_model_v2.pkl")
feature_columns = joblib.load("models/feature_columns_v2.pkl")

PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>House Price Prediction</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            background: #f4f6f8;
            margin: 0;
            padding: 40px 20px;
        }
        .container {
            max-width: 900px;
            margin: 0 auto;
            display: flex;
            gap: 30px;
            flex-wrap: wrap;
        }
        .card {
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.08);
            padding: 30px;
            flex: 1;
            min-width: 320px;
        }
        h1 { color: #1a2634; margin-top: 0; font-size: 24px; }
        .subtitle { color: #6b7785; margin-bottom: 25px; font-size: 14px; }
        label { display: block; margin-top: 14px; font-weight: 600; font-size: 13px; color: #3c4a58; }
        input, select {
            width: 100%; padding: 10px; margin-top: 5px;
            border: 1px solid #d5dae0; border-radius: 6px; font-size: 14px;
        }
        button {
            margin-top: 22px; padding: 12px 24px; width: 100%;
            background: #1a2634; color: white; border: none;
            border-radius: 6px; font-size: 15px; cursor: pointer;
        }
        button:hover { background: #2c3e50; }
        .result {
            margin-top: 22px; padding: 18px; background: #eafaf1;
            border-left: 4px solid #2ecc71; border-radius: 6px;
            font-size: 20px; font-weight: 700; color: #1a2634;
        }
        .checkbox-row { display: flex; align-items: center; margin-top: 12px; }
        .checkbox-row input { width: auto; margin-right: 8px; margin-top: 0; }
        .checkbox-row label { margin-top: 0; font-weight: 500; }
        img { width: 100%; border-radius: 6px; }
        .model-badge {
            display: inline-block; background: #eef2f5; color: #3c4a58;
            padding: 4px 10px; border-radius: 12px; font-size: 12px; margin-bottom: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="card">
            <div class="model-badge">Model: Linear Regression | R² = 0.653</div>
            <h1>House Price Predictor</h1>
            <div class="subtitle">Enter property details to estimate market price</div>

            <form method="POST">
                <label>Area (sq ft)</label>
                <input type="number" step="any" name="area" required value="{{ f.area }}">

                <label>Bedrooms</label>
                <input type="number" name="bedrooms" required value="{{ f.bedrooms }}">

                <label>Bathrooms</label>
                <input type="number" name="bathrooms" required value="{{ f.bathrooms }}">

                <label>Stories</label>
                <input type="number" name="stories" required value="{{ f.stories }}">

                <label>Parking Spaces</label>
                <input type="number" name="parking" required value="{{ f.parking }}">

                <label>Furnishing Status</label>
                <select name="furnishingstatus">
                    <option value="furnished" {{ 'selected' if f.furnishingstatus == 'furnished' else '' }}>Furnished</option>
                    <option value="semi-furnished" {{ 'selected' if f.furnishingstatus == 'semi-furnished' else '' }}>Semi-Furnished</option>
                    <option value="unfurnished" {{ 'selected' if f.furnishingstatus == 'unfurnished' else '' }}>Unfurnished</option>
                </select>

                <div class="checkbox-row">
                    <input type="checkbox" name="mainroad" {{ 'checked' if f.mainroad else '' }}>
                    <label>On Main Road</label>
                </div>
                <div class="checkbox-row">
                    <input type="checkbox" name="guestroom" {{ 'checked' if f.guestroom else '' }}>
                    <label>Guest Room</label>
                </div>
                <div class="checkbox-row">
                    <input type="checkbox" name="basement" {{ 'checked' if f.basement else '' }}>
                    <label>Basement</label>
                </div>
                <div class="checkbox-row">
                    <input type="checkbox" name="hotwaterheating" {{ 'checked' if f.hotwaterheating else '' }}>
                    <label>Hot Water Heating</label>
                </div>
                <div class="checkbox-row">
                    <input type="checkbox" name="airconditioning" {{ 'checked' if f.airconditioning else '' }}>
                    <label>Air Conditioning</label>
                </div>
                <div class="checkbox-row">
                    <input type="checkbox" name="prefarea" {{ 'checked' if f.prefarea else '' }}>
                    <label>Preferred Area</label>
                </div>

                <button type="submit">Predict Price</button>
            </form>

            {% if prediction %}
            <div class="result">Predicted Price: ₹ {{ prediction }}</div>
            {% endif %}
        </div>

        <div class="card">
            <h1>What Drives Price?</h1>
            <div class="subtitle">Feature impact from the trained model</div>
            <img src="/chart" alt="Feature importance chart">
        </div>
    </div>
</body>
</html>
"""

DEFAULTS = {
    "area": 6000, "bedrooms": 3, "bathrooms": 2, "stories": 2, "parking": 1,
    "furnishingstatus": "semi-furnished",
    "mainroad": True, "guestroom": False, "basement": False,
    "hotwaterheating": False, "airconditioning": True, "prefarea": False
}

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    f = DEFAULTS.copy()

    if request.method == 'POST':
        f["area"] = request.form["area"]
        f["bedrooms"] = request.form["bedrooms"]
        f["bathrooms"] = request.form["bathrooms"]
        f["stories"] = request.form["stories"]
        f["parking"] = request.form["parking"]
        f["furnishingstatus"] = request.form["furnishingstatus"]
        f["mainroad"] = "mainroad" in request.form
        f["guestroom"] = "guestroom" in request.form
        f["basement"] = "basement" in request.form
        f["hotwaterheating"] = "hotwaterheating" in request.form
        f["airconditioning"] = "airconditioning" in request.form
        f["prefarea"] = "prefarea" in request.form

        row = {col: 0 for col in feature_columns}
        row["area"] = float(f["area"])
        row["bedrooms"] = float(f["bedrooms"])
        row["bathrooms"] = float(f["bathrooms"])
        row["stories"] = float(f["stories"])
        row["parking"] = float(f["parking"])
        row["mainroad"] = 1 if f["mainroad"] else 0
        row["guestroom"] = 1 if f["guestroom"] else 0
        row["basement"] = 1 if f["basement"] else 0
        row["hotwaterheating"] = 1 if f["hotwaterheating"] else 0
        row["airconditioning"] = 1 if f["airconditioning"] else 0
        row["prefarea"] = 1 if f["prefarea"] else 0

        if f["furnishingstatus"] == "semi-furnished":
            row["furnishingstatus_semi-furnished"] = 1
        elif f["furnishingstatus"] == "unfurnished":
            row["furnishingstatus_unfurnished"] = 1

        features = np.array([[row[col] for col in feature_columns]])
        result = model.predict(features)
        prediction = f"{result[0]:,.0f}"

    return render_template_string(PAGE, prediction=prediction, f=f)

@app.route('/chart')
def chart():
    with open("outputs/feature_importance.png", "rb") as img:
        return app.response_class(img.read(), mimetype='image/png')

if __name__ == "__main__":
    app.run(debug=True)