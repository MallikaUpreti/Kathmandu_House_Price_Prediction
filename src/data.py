
import re
import pandas as pd

# ==========================================
# FILE PATHS
# ==========================================

RAW_FILE = "data/raw/Nepali_house_dataset.csv"
OUTPUT_FILE = "data/processed/kathmandu_house_prices_cleaned.csv"


# ==========================================
# 1. CONVERT PRICE INTO NPR
# ==========================================

def convert_price_to_npr(price):

    if pd.isna(price):
        return None

    value = str(price).strip().lower()

    # Exclude prices that are not total property prices
    if "call" in value or "/" in value:
        return None

    value = value.replace("rs.", "").replace("rs", "")
    value = value.replace(",", "").strip()

    try:
        if "cr" in value:
            number = float(
                re.search(r"\d+(?:\.\d+)?", value).group()
            )
            return number * 10_000_000

        if "lac" in value or "lakh" in value:
            number = float(
                re.search(r"\d+(?:\.\d+)?", value).group()
            )
            return number * 100_000

        return float(value)

    except (ValueError, AttributeError):
        return None


# ==========================================
# 2. CLEAN DATASET
# ==========================================

def clean_dataset():

    df = pd.read_csv(RAW_FILE)

    print("Original records:", len(df))

    # Select Kathmandu listings
    location_mask = df["LOCATION"].str.contains(
        "Kathmandu",
        case=False,
        na=False
    )

    # Select sale listings
    sale_mask = df["TITLE"].str.contains(
        "sale",
        case=False,
        na=False
    )

    # Exclude rental listings
    rent_mask = df["TITLE"].str.contains(
        "rent",
        case=False,
        na=False
    )

    df = df[
        location_mask & sale_mask & ~rent_mask
    ].copy()

    print("Kathmandu sale records:", len(df))

    # Convert prices into NPR
    df["price_npr"] = df["PRICE"].apply(
        convert_price_to_npr
    )

    # Remove records without valid prices
    df = df.dropna(
        subset=["price_npr"]
    ).copy()

    # Remove duplicate records
    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates().copy()

    # Save cleaned dataset
    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n========== CLEANING SUMMARY ==========")

    print("Duplicates removed:", duplicate_count)
    print("Records after cleaning:", len(df))

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nPrice statistics:")
    print(df["price_npr"].describe())

    print("\nCleaned dataset saved to:", OUTPUT_FILE)


# ==========================================
# 3. INSPECT CLEANED DATASET
# ==========================================

def inspect_dataset():

    df = pd.read_csv(OUTPUT_FILE)

    print("\n========== PRICE OUTLIERS ==========")

    print("\n10 Lowest prices:")
    print(
        df["price_npr"]
        .sort_values()
        .head(10)
    )

    print("\n10 Highest prices:")
    print(
        df["price_npr"]
        .sort_values(ascending=False)
        .head(10)
    )

    print("\n========== FEATURE SUMMARY ==========")

    columns = [
        "LAND AREA",
        "BUILDUP AREA",
        "FLOOR",
        "BEDROOM",
        "BATHROOM",
        "BUILT YEAR"
    ]

    print(df[columns].describe())

    print("\n========== MISSING VALUE PERCENTAGE ==========")

    missing_percentage = (
        df.isnull().mean() * 100
    ).round(2)

    print(missing_percentage)


# ==========================================
# 4. INVESTIGATE SUSPICIOUS RECORDS
# ==========================================

def investigate_suspicious_records():

    df = pd.read_csv(OUTPUT_FILE)

    print("\n========== LOW PRICE RECORDS ==========")

    low_prices = df.nsmallest(
        10,
        "price_npr"
    )

    print(
        low_prices[
            [
                "TITLE",
                "LOCATION",
                "PRICE",
                "LAND AREA",
                "FLOOR",
                "BEDROOM",
                "BATHROOM"
            ]
        ].to_string(index=False)
    )

    print("\n========== HIGH PRICE RECORDS ==========")

    high_prices = df.nlargest(
        10,
        "price_npr"
    )

    print(
        high_prices[
            [
                "TITLE",
                "LOCATION",
                "PRICE",
                "LAND AREA",
                "FLOOR",
                "BEDROOM",
                "BATHROOM"
            ]
        ].to_string(index=False)
    )

    print("\n========== SUSPICIOUS BEDROOM COUNTS ==========")

    suspicious_bedrooms = df[
        df["BEDROOM"] > 10
    ]

    if suspicious_bedrooms.empty:

        print("No records with more than 10 bedrooms.")

    else:

        print(
            suspicious_bedrooms[
                [
                    "TITLE",
                    "LOCATION",
                    "PRICE",
                    "BEDROOM",
                    "BATHROOM"
                ]
            ].to_string(index=False)
        )


# ==========================================
# 5. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    clean_dataset()

    inspect_dataset()

    investigate_suspicious_records()
