
import pandas as pd

FILE_PATH = "data/processed/kathmandu_house_prices_cleaned.csv"

df = pd.read_csv(FILE_PATH)

title = df["TITLE"].fillna("").str.lower().str.strip()

commercial = title.str.contains(
    r"\bcommercial\b|\bsemi[\s-]*commercial\b|\bbusiness complex\b",
    regex=True
)

restaurant = title.str.contains(
    r"^\s*restaurant\b.*\b(?:sale|selling)\b|\brestaurant\s+(?:for sale|on sale)\b",
    regex=True
)

land_price = title.str.contains(r"\bland price\b", regex=True)

residential = title.str.contains(
    r"\bhouse\b|\bbungalow\b|\bbunglow\b|\bbanglow\b|"
    r"\bvilla\b|\bmansion\b|\bresidential\b|\bhome\b",
    regex=True
)

eligible = (
    residential
    & ~commercial
    & ~restaurant
    & ~land_price
    & (df["price_npr"] >= 1_000_000)
)

data = df.loc[eligible].copy()

print("\n========== LAND AREA: UNUSUAL FORMATS ==========")

land = data["LAND AREA"].dropna().astype(str).str.strip()

other_land = land[
    ~land.str.contains(r"aana", case=False, regex=True)
]

print("Non-aana records:", len(other_land))
print(other_land.value_counts().head(50).to_string())

print("\n========== LAND AREA: UNIQUE UNIT TYPES ==========")
print(
    land.str.extract(
        r"([a-zA-Z]+(?:-[a-zA-Z]+)*)\s*$",
        expand=False
    ).value_counts().to_string()
)

print("\n========== ROAD ACCESS: UNUSUAL FORMATS ==========")
road = data["ROAD ACCESS"].dropna().astype(str).str.strip()

print(
    road[~road.str.contains(r"feet", case=False, regex=True)]
    .value_counts()
    .head(30)
    .to_string()
)

print("\n========== BUILT YEAR: NON-STANDARD FORMATS ==========")
year = data["BUILT YEAR"].dropna().astype(str).str.strip()

print(
    year[~year.str.contains(r"B\.S", case=False, regex=True)]
    .value_counts()
    .head(30)
    .to_string()
)

print("\n========== RAW AMENITIES EXAMPLES ==========")
for value in data["AMENITIES"].head(5):
    print(repr(value))

print("\n========== DATASET SIZE ==========")
print("Eligible records:", len(data))
