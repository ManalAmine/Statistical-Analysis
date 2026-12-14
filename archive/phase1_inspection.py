"""Simple, reproducible Phase 1 inspection of data.csv."""

import numpy as np
import pandas as pd


df = pd.read_csv("data.csv")

# Small derived variables used only for checking the data.
df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
df["total_guests"] = (
    df["adults"] + df["children"].fillna(0) + df["babies"]
)

print("DATASET")
print(f"Rows: {len(df):,}")
print(f"Columns: {df.shape[1] - 2}")  # Excludes the two derived check variables.
print(f"Canceled: {df['is_canceled'].sum():,}")
print(f"Not canceled: {(df['is_canceled'] == 0).sum():,}")
print(f"Cancellation rate: {df['is_canceled'].mean():.3%}")

print("\nCOLUMN TYPES")
print(df.drop(columns=["total_nights", "total_guests"]).dtypes)

print("\nMISSING VALUES")
missing = df.isna().sum()
print(missing[missing > 0])

print("\nREPEATED ROWS")
original_columns = df.columns.difference(["total_nights", "total_guests"])
repeated = df.duplicated(subset=original_columns)
unique_rows = df.drop_duplicates(subset=original_columns)
print(f"Identical rows beyond the first: {repeated.sum():,}")
print(f"Cancellation rate, all rows: {df['is_canceled'].mean():.3%}")
print(f"Cancellation rate, one copy per row pattern: {unique_rows['is_canceled'].mean():.3%}")

print("\nLEAD TIME BY CANCELLATION STATUS")
print(df.groupby("is_canceled")["lead_time"].agg(["count", "mean", "median", "std"]))

lead_bins = [-1, 7, 30, 90, 180, 365, np.inf]
lead_labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]
df["lead_time_group"] = pd.cut(
    df["lead_time"], bins=lead_bins, labels=lead_labels
)
print("\nCANCELLATION RATE BY LEAD-TIME GROUP")
print(
    df.groupby("lead_time_group", observed=True)["is_canceled"]
    .agg(bookings="size", canceled="sum", cancellation_rate="mean")
)

for column in ["hotel", "deposit_type", "is_repeated_guest", "arrival_date_month"]:
    print(f"\nCANCELLATION RATE BY {column.upper()}")
    print(
        df.groupby(column, dropna=False)["is_canceled"]
        .agg(bookings="size", canceled="sum", cancellation_rate="mean")
    )

checks = {
    "zero-night bookings": df["total_nights"].eq(0),
    "zero-guest bookings": df["total_guests"].eq(0),
    "negative ADR": df["adr"].lt(0),
    "zero ADR": df["adr"].eq(0),
    "ADR above 500": df["adr"].gt(500),
    "adults above 10": df["adults"].gt(10),
}

print("\nVALUES REQUIRING REVIEW")
for label, condition in checks.items():
    print(f"{label}: {condition.sum():,}")

print("\nADR PERCENTILES")
print(df["adr"].quantile([0.01, 0.50, 0.99, 0.999, 1.00]))

