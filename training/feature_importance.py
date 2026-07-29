import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

model = joblib.load("models/house_price_model_v2.pkl")
columns = joblib.load("models/feature_columns_v2.pkl")

coefficients = pd.Series(model.coef_, index=columns).sort_values()

plt.figure(figsize=(8, 6))
coefficients.plot(kind="barh", color="#2c3e50")
plt.title("Feature Impact on House Price (Linear Regression Coefficients)")
plt.xlabel("Coefficient Value")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")

print("Feature importance chart saved to outputs/feature_importance.png")
print()
print(coefficients.sort_values(ascending=False))