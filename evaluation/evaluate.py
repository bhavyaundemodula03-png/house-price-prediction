import pandas as pd
import joblib

from sklearn.metrics import r2_score

model = joblib.load("models/house_price_model.pkl")

df = pd.read_csv("data/processed/clean_house_prices.csv")

X = df.drop("Price", axis=1)
y = df["Price"]

prediction = model.predict(X)

score = r2_score(y, prediction)

print("R2 Score :", score)

with open("outputs/evaluation_report.txt", "w") as file:
    file.write(f"R2 Score : {score}")