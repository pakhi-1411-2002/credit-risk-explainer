from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker


fake = Faker()
random.seed(42)
np.random.seed(42)


# -----------------------------
# Configuration
# -----------------------------
NUM_USERS = 1000
TARGET_ROWS = 500_000
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2025, 12, 31)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "transactions.csv"
PARQUET_PATH = OUTPUT_DIR / "transactions.parquet"


# -----------------------------
# Merchant pools by category
# -----------------------------
CATEGORY_MERCHANTS = {
    "groceries": ["Tesco", "Sainsbury's", "Aldi", "Lidl", "Asda", "Morrisons"],
    "rent": ["Landlord Transfer", "Property Mgmt Co", "City Housing"],
    "utilities": ["British Gas", "Thames Water", "Octopus Energy", "Council Tax"],
    "transport": ["TfL", "Uber", "National Rail", "Bolt", "Shell", "BP"],
    "dining": ["McDonald's", "KFC", "Pret", "Nando's", "Costa", "Starbucks"],
    "shopping": ["Amazon", "H&M", "Zara", "Uniqlo", "Primark", "ASOS"],
    "entertainment": ["Netflix", "Spotify", "Cineworld", "Steam", "Apple Media"],
    "healthcare": ["Boots", "Superdrug", "NHS Payment", "Local Pharmacy"],
    "education": ["Udemy", "Coursera", "Bookshop", "Stationery World"],
    "emi": ["Loan EMI", "Credit Card EMI", "Car Finance", "Phone Installment"],
    "travel": ["Booking.com", "Airbnb", "Ryanair", "easyJet", "Trainline"],
    "luxury": ["Selfridges", "Harrods", "Designer Boutique", "Luxury Watches"],
}


ESSENTIAL_CATEGORIES = {
    "groceries",
    "rent",
    "utilities",
    "transport",
    "healthcare",
    "education",
    "emi",
}

NON_ESSENTIAL_CATEGORIES = {
    "dining",
    "shopping",
    "entertainment",
    "travel",
    "luxury",
}


# -----------------------------
# Archetypes
# -----------------------------
@dataclass
class Archetype:
    name: str
    monthly_txn_mean: float
    category_weights: dict[str, float]
    amount_ranges: dict[str, tuple[float, float]]
    salary_day_bias: float
    weekend_boost: float
    nov_dec_shopping_boost: float


ARCHETYPES = {
    "healthy": Archetype(
        name="healthy",
        monthly_txn_mean=18,
        category_weights={
            "groceries": 0.23,
            "rent": 0.05,
            "utilities": 0.08,
            "transport": 0.12,
            "dining": 0.08,
            "shopping": 0.08,
            "entertainment": 0.07,
            "healthcare": 0.07,
            "education": 0.05,
            "emi": 0.07,
            "travel": 0.06,
            "luxury": 0.04,
        },
        amount_ranges={
            "groceries": (12, 95),
            "rent": (600, 1400),
            "utilities": (30, 180),
            "transport": (5, 60),
            "dining": (8, 45),
            "shopping": (15, 120),
            "entertainment": (5, 40),
            "healthcare": (6, 90),
            "education": (10, 150),
            "emi": (80, 350),
            "travel": (30, 250),
            "luxury": (120, 500),
        },
        salary_day_bias=1.25,
        weekend_boost=1.10,
        nov_dec_shopping_boost=1.25,
    ),
    "impulse_buyer": Archetype(
        name="impulse_buyer",
        monthly_txn_mean=25,
        category_weights={
            "groceries": 0.14,
            "rent": 0.04,
            "utilities": 0.05,
            "transport": 0.10,
            "dining": 0.14,
            "shopping": 0.18,
            "entertainment": 0.12,
            "healthcare": 0.04,
            "education": 0.03,
            "emi": 0.05,
            "travel": 0.06,
            "luxury": 0.05,
        },
        amount_ranges={
            "groceries": (10, 80),
            "rent": (550, 1300),
            "utilities": (25, 160),
            "transport": (5, 55),
            "dining": (10, 65),
            "shopping": (20, 180),
            "entertainment": (8, 75),
            "healthcare": (5, 70),
            "education": (8, 80),
            "emi": (60, 300),
            "travel": (40, 280),
            "luxury": (150, 700),
        },
        salary_day_bias=1.60,
        weekend_boost=1.35,
        nov_dec_shopping_boost=1.60,
    ),
    "debt_spiral": Archetype(
        name="debt_spiral",
        monthly_txn_mean=24,
        category_weights={
            "groceries": 0.16,
            "rent": 0.05,
            "utilities": 0.07,
            "transport": 0.09,
            "dining": 0.10,
            "shopping": 0.11,
            "entertainment": 0.08,
            "healthcare": 0.05,
            "education": 0.02,
            "emi": 0.16,
            "travel": 0.03,
            "luxury": 0.08,
        },
        amount_ranges={
            "groceries": (12, 90),
            "rent": (500, 1200),
            "utilities": (25, 170),
            "transport": (6, 50),
            "dining": (8, 55),
            "shopping": (20, 150),
            "entertainment": (7, 50),
            "healthcare": (5, 80),
            "education": (5, 50),
            "emi": (120, 500),
            "travel": (30, 180),
            "luxury": (140, 650),
        },
        salary_day_bias=1.35,
        weekend_boost=1.15,
        nov_dec_shopping_boost=1.35,
    ),
    "recovering": Archetype(
        name="recovering",
        monthly_txn_mean=20,
        category_weights={
            "groceries": 0.21,
            "rent": 0.05,
            "utilities": 0.08,
            "transport": 0.11,
            "dining": 0.09,
            "shopping": 0.09,
            "entertainment": 0.08,
            "healthcare": 0.08,
            "education": 0.06,
            "emi": 0.09,
            "travel": 0.03,
            "luxury": 0.03,
        },
        amount_ranges={
            "groceries": (12, 85),
            "rent": (600, 1300),
            "utilities": (30, 170),
            "transport": (5, 50),
            "dining": (7, 40),
            "shopping": (12, 100),
            "entertainment": (6, 35),
            "healthcare": (8, 90),
            "education": (8, 110),
            "emi": (90, 380),
            "travel": (25, 160),
            "luxury": (100, 350),
        },
        salary_day_bias=1.10,
        weekend_boost=1.05,
        nov_dec_shopping_boost=1.10,
    ),
    "balanced_family": Archetype(
        name="balanced_family",
        monthly_txn_mean=22,
        category_weights={
            "groceries": 0.24,
            "rent": 0.05,
            "utilities": 0.09,
            "transport": 0.11,
            "dining": 0.07,
            "shopping": 0.09,
            "entertainment": 0.05,
            "healthcare": 0.09,
            "education": 0.06,
            "emi": 0.07,
            "travel": 0.05,
            "luxury": 0.03,
        },
        amount_ranges={
            "groceries": (18, 120),
            "rent": (700, 1500),
            "utilities": (40, 220),
            "transport": (7, 65),
            "dining": (10, 50),
            "shopping": (18, 140),
            "entertainment": (8, 35),
            "healthcare": (10, 120),
            "education": (10, 180),
            "emi": (80, 360),
            "travel": (35, 220),
            "luxury": (120, 400),
        },
        salary_day_bias=1.20,
        weekend_boost=1.08,
        nov_dec_shopping_boost=1.20,
    ),
}


ARCHETYPE_DISTRIBUTION = {
    "healthy": 0.28,
    "impulse_buyer": 0.24,
    "debt_spiral": 0.18,
    "recovering": 0.16,
    "balanced_family": 0.14,
}


# -----------------------------
# Helpers
# -----------------------------
def weighted_choice(weight_map: dict[str, float]) -> str:
    keys = list(weight_map.keys())
    weights = np.array(list(weight_map.values()), dtype=float)
    weights = weights / weights.sum()
    return np.random.choice(keys, p=weights)


def random_date_with_bias(start: datetime, end: datetime, archetype: Archetype) -> datetime:
    """
    Pick a date with:
    - salary cycle weighting (days 1-5 slightly more likely)
    - weekend/weekday effects
    - Nov/Dec shopping boost
    """
    total_days = (end - start).days + 1

    while True:
        offset = np.random.randint(0, total_days)
        dt = start + timedelta(days=int(offset))

        weight = 1.0

        # salary cycle: days 1-5 more likely
        if 1 <= dt.day <= 5:
            weight *= archetype.salary_day_bias

        # weekend boost
        if dt.weekday() >= 5:
            weight *= archetype.weekend_boost

        # Nov/Dec seasonal multiplier
        if dt.month in (11, 12):
            weight *= archetype.nov_dec_shopping_boost

        # accept-reject sampling
        max_possible_weight = 3.0
        if np.random.rand() < min(weight / max_possible_weight, 1.0):
            return dt


def sample_amount(category: str, archetype: Archetype, tx_date: datetime, user_progress: float) -> float:
    low, high = archetype.amount_ranges[category]

    # base draw: right-skewed spending
    amount = np.random.lognormal(mean=math.log((low + high) / 2), sigma=0.45)

    # clamp to category range
    amount = max(low, min(amount, high))

    # seasonal shopping boost in Nov/Dec for selected categories
    if tx_date.month in (11, 12) and category in {"shopping", "luxury", "travel", "entertainment"}:
        amount *= 1.40

    # debt spiral gets worse over time
    if archetype.name == "debt_spiral" and category in {"emi", "shopping", "luxury"}:
        amount *= 1.0 + (0.35 * user_progress)

    # recovering gets slightly better over time
    if archetype.name == "recovering" and category in {"shopping", "luxury", "dining"}:
        amount *= 1.0 - (0.20 * user_progress)

    return round(float(amount), 2)


def sample_category(archetype: Archetype, tx_date: datetime, is_weekend: bool) -> str:
    weights = archetype.category_weights.copy()

    # weekends = more dining, shopping, entertainment, travel
    if is_weekend:
        for cat in ["dining", "shopping", "entertainment", "travel"]:
            weights[cat] = weights.get(cat, 0) * 1.20

    # salary days = more shopping/luxury risk
    if 1 <= tx_date.day <= 5:
        for cat in ["shopping", "luxury", "travel"]:
            weights[cat] = weights.get(cat, 0) * 1.20

    # Nov/Dec shopping season
    if tx_date.month in (11, 12):
        for cat in ["shopping", "luxury", "travel", "entertainment"]:
            weights[cat] = weights.get(cat, 0) * 1.40

    return weighted_choice(weights)


def merchant_for_category(category: str) -> str:
    return random.choice(CATEGORY_MERCHANTS[category])


def generate_users(num_users: int) -> pd.DataFrame:
    archetype_names = list(ARCHETYPE_DISTRIBUTION.keys())
    archetype_probs = list(ARCHETYPE_DISTRIBUTION.values())

    users = []
    for i in range(1, num_users + 1):
        users.append(
            {
                "user_id": f"U{i:04d}",
                "archetype": np.random.choice(archetype_names, p=archetype_probs),
            }
        )

    return pd.DataFrame(users)


def transactions_for_user(user_id: str, archetype_name: str, start: datetime, end: datetime) -> list[dict]:
    archetype = ARCHETYPES[archetype_name]
    total_months = ((end.year - start.year) * 12) + (end.month - start.month) + 1

    # monthly counts around archetype average
    monthly_counts = np.random.poisson(lam=archetype.monthly_txn_mean, size=total_months)
    monthly_counts = np.maximum(monthly_counts, 8)

    rows = []
    month_index = 0

    current = datetime(start.year, start.month, 1)
    while current <= end:
        count = int(monthly_counts[month_index])
        user_progress = month_index / max(total_months - 1, 1)

        for _ in range(count):
            tx_date = random_date_with_bias(
                max(current, start),
                min(month_end(current), end),
                archetype,
            )
            is_weekend = tx_date.weekday() >= 5

            category = sample_category(archetype, tx_date, is_weekend)
            merchant = merchant_for_category(category)
            amount = sample_amount(category, archetype, tx_date, user_progress)
            is_essential = int(category in ESSENTIAL_CATEGORIES)

            rows.append(
                {
                    "user_id": user_id,
                    "date": tx_date.date().isoformat(),
                    "amount": amount,
                    "merchant": merchant,
                    "category": category,
                    "is_essential": is_essential,
                    "archetype": archetype.name,
                }
            )

        current = next_month(current)
        month_index += 1

    return rows


def month_end(dt: datetime) -> datetime:
    if dt.month == 12:
        return datetime(dt.year, 12, 31)
    nxt = datetime(dt.year, dt.month + 1, 1)
    return nxt - timedelta(days=1)


def next_month(dt: datetime) -> datetime:
    if dt.month == 12:
        return datetime(dt.year + 1, 1, 1)
    return datetime(dt.year, dt.month + 1, 1)


def downsample_or_upsample(df: pd.DataFrame, target_rows: int) -> pd.DataFrame:
    current_rows = len(df)

    if current_rows == target_rows:
        return df

    if current_rows > target_rows:
        return df.sample(n=target_rows, random_state=42).sort_values(["user_id", "date"]).reset_index(drop=True)

    needed = target_rows - current_rows
    extra = df.sample(n=needed, replace=True, random_state=42).copy()

    # slightly perturb duplicated sampled rows to avoid exact clones
    extra["amount"] = (extra["amount"] * np.random.uniform(0.92, 1.08, size=len(extra))).round(2)

    combined = pd.concat([df, extra], ignore_index=True)
    return combined.sort_values(["user_id", "date"]).reset_index(drop=True)


def build_dataset() -> pd.DataFrame:
    users_df = generate_users(NUM_USERS)

    all_rows = []
    for _, row in users_df.iterrows():
        user_rows = transactions_for_user(
            user_id=row["user_id"],
            archetype_name=row["archetype"],
            start=START_DATE,
            end=END_DATE,
        )
        all_rows.extend(user_rows)

    df = pd.DataFrame(all_rows)

    # target exact row count
    df = downsample_or_upsample(df, TARGET_ROWS)

    # final output columns for this step
    df = df[["user_id", "date", "amount", "merchant", "category", "is_essential", "archetype"]]

    return df


def quick_validation(df: pd.DataFrame) -> None:
    print("\n--- QUICK VALIDATION ---")
    print(f"Rows: {len(df):,}")
    print(f"Users: {df['user_id'].nunique():,}")
    print("\nArchetype distribution:")
    print(df["archetype"].value_counts(normalize=True).round(3))
    print("\nCategory distribution:")
    print(df["category"].value_counts(normalize=True).round(3))
    print("\nEssential ratio:")
    print(df["is_essential"].mean().round(3))
    print("\nDate range:")
    print(df["date"].min(), "to", df["date"].max())

    nov_dec = pd.to_datetime(df["date"]).dt.month.isin([11, 12]).mean()
    weekend = pd.to_datetime(df["date"]).dt.weekday >= 5
    print("\nWeekend transaction share:")
    print(round(float(weekend.mean()), 3))
    print("\nNov/Dec transaction share:")
    print(round(float(nov_dec), 3))


if __name__ == "__main__":
    print("Generating synthetic transactions...")
    df = build_dataset()

    df.to_csv(CSV_PATH, index=False)
    df.to_parquet(PARQUET_PATH, index=False)

    quick_validation(df)

    print(f"\nSaved CSV to: {CSV_PATH}")
    print(f"Saved Parquet to: {PARQUET_PATH}")