"""
SWYNEX Data Analyst Internship – Task 1
Data preparation using the public Titanic dataset.
"""
from pathlib import Path
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

# 1. Load source data
df = pd.read_csv(DATA_URL)
print("Original shape:", df.shape)

# 2. Inspect data quality
print("\nMissing values before cleaning:\n", df.isna().sum())
print("\nExact duplicate rows before cleaning:", df.duplicated().sum())

# 3. Remove exact duplicate rows only
df = df.drop_duplicates().copy()

# 4. Handle missing values
if "age" in df.columns:
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["age"] = df["age"].fillna(df["age"].median())

if "embarked" in df.columns and df["embarked"].isna().any():
    mode_values = df["embarked"].mode(dropna=True)
    if not mode_values.empty:
        df["embarked"] = df["embarked"].fillna(mode_values.iloc[0])

# 5. Drop deck because it has a high proportion of missing values.
if "deck" in df.columns:
    missing_fraction = df["deck"].isna().mean()
    print(f"\nMissing fraction in deck: {missing_fraction:.1%}")
    if missing_fraction > 0.50:
        df = df.drop(columns=["deck"])

# 6. Convert data types
integer_columns = ["survived", "pclass", "sibsp", "parch"]
numeric_columns = ["age", "fare"]
boolean_columns = ["adult_male", "alone"]
categorical_columns = [
    "sex", "embarked", "class", "who", "embark_town", "alive"
]

for column in integer_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

for column in boolean_columns:
    if column in df.columns:
        # Convert only recognized true/false values; preserve missing values if any.
        df[column] = df[column].astype("boolean")

for column in categorical_columns:
    if column in df.columns:
        df[column] = df[column].astype("category")

# 7. Validate and export
print("\nCleaned shape:", df.shape)
print("\nMissing values after cleaning:\n", df.isna().sum())
print("\nData types after cleaning:\n", df.dtypes)
print("\nExact duplicate rows after cleaning:", df.duplicated().sum())

output_path = OUTPUT_DIR / "titanic_cleaned.csv"
df.to_csv(output_path, index=False)
print(f"\nCleaned dataset saved to: {output_path}")
