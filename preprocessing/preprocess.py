import pandas as pd

# Load raw dataset
df = pd.read_csv("data/raw/house_prices.csv")

# Remove missing values and duplicate records
df = df.dropna()
df = df.drop_duplicates()

# Rename columns to match project convention
df = df.rename(columns={
    "Square_Footage": "Area",
    "Num_Bedrooms": "Bedrooms",
    "Num_Bathrooms": "Bathrooms",
    "Garage_Size": "Parking",
    "House_Price": "Price"
})

# Compute Age from Year_Built (dataset is from 2026)
df["Age"] = 2026 - df["Year_Built"]
df = df.drop(columns=["Year_Built"])

# Keep only the columns needed downstream (matches app.py's expected features)
df = df[["Area", "Bedrooms", "Bathrooms", "Parking", "Age", "Neighborhood_Quality", "Lot_Size", "Price"]]

# Save cleaned dataset
df.to_csv("data/processed/clean_house_prices.csv", index=False)

print("Preprocessing Completed Successfully")