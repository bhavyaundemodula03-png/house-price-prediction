import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# Load processed dataset
df = pd.read_csv("data/processed/clean_housing_v2.csv")

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# Model 1: Linear Regression
# ---------------------------
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

lr_r2 = r2_score(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)

print("Linear Regression")
print("------------------")
print("R2 Score :", lr_r2)
print("MAE      :", lr_mae)
print()

# ---------------------------
# Model 2: Random Forest
# ---------------------------
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

rf_r2 = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)

print("Random Forest")
print("------------------")
print("R2 Score :", rf_r2)
print("MAE      :", rf_mae)
print()

# ---------------------------
# Pick the better model
# ---------------------------
if rf_r2 > lr_r2:
    best_model = rf_model
    best_name = "Random Forest"
    best_r2 = rf_r2
else:
    best_model = lr_model
    best_name = "Linear Regression"
    best_r2 = lr_r2

joblib.dump(best_model, "models/house_price_model_v2.pkl")
joblib.dump(list(X.columns), "models/feature_columns_v2.pkl")

print(f"Best Model: {best_name} (R2 = {best_r2:.4f})")
print("Saved as models/house_price_model_v2.pkl")