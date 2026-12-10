
import pandas as pd
import re
import ast


def prepare_features(
    input_path="data/processed/kathmandu_house_prices_cleaned.csv",
    output_path="data/processed/kathmandu_modeling_data.csv"
):
    df = pd.read_csv(input_path)

    # 1. Filter residential house listings
    residential_pattern = (
        r"\bhouse\b|\bbungalow\b|\bbunglow\b|\bbanglow\b|"
        r"\bvilla\b|\bmansion\b|\bresidential\b|\bhome\b"
    )

    commercial_pattern = (
        r"\bcommercial\b|"
        r"\bsemi[\s-]*commercial\b|"
        r"\bbusiness complex\b"
    )

    restaurant_pattern = (
        r"^\s*restaurant\b.*\b(?:sale|selling)\b|"
        r"\brestaurant\s+(?:for sale|on sale)\b"
    )

    land_price_pattern = r"\bland price\b"

    eligible = (
        df["TITLE"].str.contains(
            residential_pattern, case=False, na=False
        )
        & ~df["TITLE"].str.contains(
            commercial_pattern, case=False, na=False
        )
        & ~df["TITLE"].str.contains(
            restaurant_pattern, case=False, na=False
        )
        & ~df["TITLE"].str.contains(
            land_price_pattern, case=False, na=False
        )
        & (df["price_npr"] >= 1_000_000)
    )

    df = df[eligible].copy()

    # 2. Convert road access into feet
    def convert_road(value):
        if pd.isna(value):
            return None

        value = str(value).lower().replace(",", "").strip()

        if value in ["", "0 feet", "0 ft", "0"]:
            return None

        numbers = re.findall(r"\d+(?:\.\d+)?", value)

        if not numbers:
            return None

        numbers = [float(n) for n in numbers]
        road_width = sum(numbers) / len(numbers)

        if "meter" in value:
            road_width *= 3.28084

        return road_width

    df["road_access_ft"] = df["ROAD ACCESS"].apply(convert_road)

    # 3. Normalize facing direction
    def clean_facing(value):
        if pd.isna(value):
            return "Unknown"

        value = str(value).strip().upper()
        value = value.replace("/", "-").replace(" ", "")

        if value in ["", "NAN"]:
            return "Unknown"

        return value

    df["facing"] = df["FACING"].apply(clean_facing)

    # 4. Convert numeric features
    numeric_columns = {
        "FLOOR": "floor",
        "BEDROOM": "bedroom",
        "BATHROOM": "bathroom"
    }

    for original, new in numeric_columns.items():
        df[new] = pd.to_numeric(df[original], errors="coerce")

    # Handle suspicious bedroom and bathroom values
    df.loc[df["bedroom"] > 20, "bedroom"] = None
    df.loc[df["bathroom"] > 15, "bathroom"] = None

    # 5. Convert Bikram Sambat year approximately to AD
    def convert_year(value):
        if pd.isna(value):
            return None

        match = re.search(r"(20\d{2})", str(value))

        if match:
            return int(match.group(1)) - 57

        return None

    df["built_year_ad"] = df["BUILT YEAR"].apply(convert_year)

    # 6. Extract amenities
    def parse_amenities(value):
        if pd.isna(value):
            return []

        try:
            result = ast.literal_eval(str(value))
            return result if isinstance(result, list) else []
        except (ValueError, SyntaxError):
            return []

    df["amenities_list"] = df["AMENITIES"].apply(parse_amenities)

    amenity_features = {
        "amenity_parking": "Parking",
        "amenity_garden": "Garden",
        "amenity_balcony": "Balcony",
        "amenity_power_backup": "Power Backup",
        "amenity_earthquake_resistant": "Earthquake Resistant",
        "amenity_drinking_water": "Drinking Water",
        "amenity_modular_kitchen": "Modular Kitchen",
        "amenity_terrace": "Terrace",
        "amenity_drainage": "Drainage",
        "amenity_garage": "Garage"
    }

    for column, amenity in amenity_features.items():
        df[column] = df["amenities_list"].apply(
            lambda items: int(
                any(
                    amenity.lower() == str(item).strip().lower()
                    for item in items
                )
            )
        )

    # 7. Select features for machine learning
    # Land area is excluded until its measurement format is verified.
    feature_columns = [
        "LOCATION",
        "road_access_ft",
        "facing",
        "floor",
        "bedroom",
        "bathroom",
        "built_year_ad",
        *amenity_features.keys(),
        "price_npr"
    ]

    modeling_df = df[feature_columns].copy()

    modeling_df = modeling_df.rename(
        columns={"LOCATION": "location"}
    )

    # 8. Save modeling dataset
    modeling_df.to_csv(output_path, index=False)

    print("Feature engineering completed!")
    print("Residential records:", len(modeling_df))
    print("Total columns:", len(modeling_df.columns))
    print("Output saved to:", output_path)

    print("\nMissing values:")
    print(modeling_df.isnull().sum())

    print("\nDataset preview:")
    print(modeling_df.head().to_string(index=False))

    print("\nSuspicious values handled:")
    print("Bedrooms above 20:", (df["bedroom"].isna()).sum())
    print("Bathrooms above 15:", (df["bathroom"].isna()).sum())


if __name__ == "__main__":
    prepare_features()
