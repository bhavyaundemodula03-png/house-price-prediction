import pandas as pd

# Load raw dataset
df = pd.read_csv("data/raw/housing_v2.csv")

# Remove missing values and duplicates
df = df.dropna()
df = df.drop_duplicates()

# Encode Yes/No categorical columns as 1/0
binary_cols = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
for col in binary_cols:
    df[col] = df[col].map({"yes": 1, "no": 0})

# One-hot encode furnishingstatus (3 categories: furnished, semi-furnished, unfurnished)
df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True)

# Convert any boolean columns from get_dummies into 0/1 integers
for col in df.columns:
    if df[col].dtype == bool:
        df[col] = df[col].astype(int)

# Reorder so price is last
cols = [c for c in df.columns if c != "price"] + ["price"]
df = df[cols]

# Save cleaned dataset
df.to_csv("data/processed/clean_housing_v2.csv", index=False)

print("Preprocessing Completed Successfully")
print("Columns:", list(df.columns))
print("Shape:", df.shape)