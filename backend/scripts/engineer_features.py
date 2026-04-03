from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd


random.seed(42)
np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "data" / "transactions.parquet"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = PROCESSED_DIR / "transactions.parquet"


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

ALL_CATEGORIES = sorted(ESSENTIAL_CATEGORIES | NON_ESSENTIAL_CATEGORIES)

CATEGORY_SWAP_MAP = {
    "groceries": ["shopping", "dining"],
    "rent": ["utilities", "emi"],
    "utilities": ["rent", "transport"],
    "transport": ["shopping", "dining"],
    "healthcare": ["shopping", "education"],
    "education": ["shopping", "entertainment"],
    "emi": ["shopping", "luxury"],
    "dining": ["groceries", "entertainment"],
    "shopping": ["groceries", "luxury", "dining"],
    "entertainment": ["shopping", "dining"],
    "travel": ["shopping", "luxury"],
    "luxury": ["shopping", "travel"],
}


ARCHETYPE_INCOME_RANGES = {
    "healthy": (2600, 4200),
    "impulse_buyer": (2200, 3800),
    "debt_spiral": (1800, 3200),
    "recovering": (2200, 3600),
    "balanced_family": (3200, 5200),
}


ARCHETYPE_CREDIT_LIMIT_RANGES = {
    "healthy": (3000, 7000),
    "impulse_buyer": (2500, 6500),
    "debt_spiral": (1800, 5000),
    "recovering": (2200, 5500),
    "balanced_family": (3500, 8000),
}


def assign_user_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign base monthly income and credit limit per user.
    """
    users = df[["user_id", "archetype"]].drop_duplicates().copy()

    incomes = []
    limits = []

    for _, row in users.iterrows():
        archetype = row["archetype"]

        income_low, income_high = ARCHETYPE_INCOME_RANGES[archetype]
        limit_low, limit_high = ARCHETYPE_CREDIT_LIMIT_RANGES[archetype]

        monthly_income = round(float(np.random.uniform(income_low, income_high)), 2)
        credit_limit = round(float(np.random.uniform(limit_low, limit_high)), 2)

        incomes.append(monthly_income)
        limits.append(credit_limit)

    users["monthly_income"] = incomes
    users["credit_limit"] = limits

    return df.merge(users, on=["user_id", "archetype"], how="left")


def apply_behavioral_shift(df: pd.DataFrame, shift_user_frac: float = 0.12) -> pd.DataFrame:
    """
    Mid-dataset behavioural shift cohort:
    a subset of users changes spending behavior after midpoint of the date range.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    unique_users = df["user_id"].drop_duplicates().tolist()
    shift_users = set(np.random.choice(unique_users, size=max(1, int(len(unique_users) * shift_user_frac)), replace=False))

    midpoint = df["date"].min() + (df["date"].max() - df["date"].min()) / 2

    mask = df["user_id"].isin(shift_users) & (df["date"] >= midpoint)

    # shift some categories and amounts after midpoint
    non_essential_categories = {"shopping", "luxury", "dining", "entertainment", "travel"}
    essential_categories = {"groceries", "utilities", "healthcare", "education"}

    # For impulse buyers and debt spiral, increase risky spend after midpoint
    risky_mask = mask & df["archetype"].isin(["impulse_buyer", "debt_spiral"])
    df.loc[risky_mask & df["category"].isin(non_essential_categories), "amount"] *= np.random.uniform(
        1.15, 1.45, size=(risky_mask & df["category"].isin(non_essential_categories)).sum()
    )

    # For recovering users, reduce shopping/luxury and tilt toward essentials
    recovering_mask = mask & (df["archetype"] == "recovering")
    rec_idx = df.index[recovering_mask & df["category"].isin({"shopping", "luxury", "dining"})]
    if len(rec_idx) > 0:
        replace_choices = np.random.choice(list(essential_categories), size=len(rec_idx))
        df.loc[rec_idx, "category"] = replace_choices
        df.loc[rec_idx, "is_essential"] = 1
        df.loc[rec_idx, "amount"] *= np.random.uniform(0.75, 0.95, size=len(rec_idx))

    # For healthy users, slight increase in travel/shopping near later half
    healthy_mask = mask & (df["archetype"] == "healthy")
    df.loc[healthy_mask & df["category"].isin({"travel", "shopping"}), "amount"] *= np.random.uniform(
        1.05, 1.20, size=(healthy_mask & df["category"].isin({"travel", "shopping"})).sum()
    )

    df["amount"] = df["amount"].round(2)
    return df


def inject_miscategorisation(df: pd.DataFrame, frac: float = 0.03) -> pd.DataFrame:
    """
    3% category mislabelling.
    """
    df = df.copy()
    n = len(df)
    idx = np.random.choice(df.index, size=int(n * frac), replace=False)

    for i in idx:
        current_category = df.at[i, "category"]
        swap_choices = CATEGORY_SWAP_MAP.get(current_category, ALL_CATEGORIES)
        new_category = random.choice(swap_choices)
        df.at[i, "category"] = new_category
        df.at[i, "is_essential"] = int(new_category in ESSENTIAL_CATEGORIES)

    return df


def inject_duplicates(df: pd.DataFrame, frac: float = 0.015) -> pd.DataFrame:
    """
    1.5% duplicates with tiny amount perturbation on some rows.
    """
    dup_n = int(len(df) * frac)
    dup_df = df.sample(n=dup_n, replace=False, random_state=42).copy()

    perturb_mask = np.random.rand(len(dup_df)) < 0.35
    dup_df.loc[perturb_mask, "amount"] = (
        dup_df.loc[perturb_mask, "amount"] * np.random.uniform(0.98, 1.02, size=perturb_mask.sum())
    ).round(2)

    combined = pd.concat([df, dup_df], ignore_index=True)
    return combined


def inject_data_gaps(df: pd.DataFrame, user_frac: float = 0.08, drop_frac_range: tuple[float, float] = (0.15, 0.35)) -> pd.DataFrame:
    """
    Drop chunks of data for a subset of users to simulate missing periods / app inactivity / bank sync failures.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    users = df["user_id"].drop_duplicates().tolist()
    gap_users = np.random.choice(users, size=max(1, int(len(users) * user_frac)), replace=False)

    drop_indices = []

    for user in gap_users:
        user_df = df[df["user_id"] == user].sort_values("date")
        if len(user_df) < 20:
            continue

        drop_frac = np.random.uniform(*drop_frac_range)
        drop_count = max(1, int(len(user_df) * drop_frac))

        start_idx = np.random.randint(0, max(1, len(user_df) - drop_count))
        drop_slice = user_df.iloc[start_idx:start_idx + drop_count].index.tolist()
        drop_indices.extend(drop_slice)

    df = df.drop(index=drop_indices).reset_index(drop=True)
    return df


def add_month_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].dt.to_period("M").astype(str)

    monthly_user_spend = (
        df.groupby(["user_id", "year_month"], as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "monthly_total_spend"})
    )

    df = df.merge(monthly_user_spend, on=["user_id", "year_month"], how="left")
    df["monthly_spend_ratio"] = (df["amount"] / df["monthly_total_spend"]).fillna(0).round(6)

    return df


def add_credit_utilization(df: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate credit utilization based on monthly non-essential + EMI burden relative to credit limit.
    """
    df = df.copy()

    util_weight = np.where(df["is_essential"] == 0, 1.0, 0.35)
    util_weight = np.where(df["category"] == "emi", 0.85, util_weight)

    df["util_amount"] = df["amount"] * util_weight

    monthly_util = (
        df.groupby(["user_id", "year_month"], as_index=False)["util_amount"]
        .sum()
        .rename(columns={"util_amount": "monthly_util_amount"})
    )

    df = df.merge(monthly_util, on=["user_id", "year_month"], how="left")
    df["credit_utilization"] = (df["monthly_util_amount"] / df["credit_limit"]).clip(0, 1.5).round(4)

    return df


def add_missed_payment_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate missed payments, mostly linked to EMI users with higher stress.
    """
    df = df.copy()

    base_prob = np.full(len(df), 0.01)

    base_prob += np.where(df["archetype"] == "debt_spiral", 0.10, 0.0)
    base_prob += np.where(df["archetype"] == "recovering", 0.03, 0.0)
    base_prob += np.where(df["category"] == "emi", 0.08, 0.0)
    base_prob += np.where(df["credit_utilization"] > 0.60, 0.06, 0.0)
    base_prob += np.where(df["credit_utilization"] > 0.85, 0.08, 0.0)

    probs = np.clip(base_prob, 0, 0.75)
    df["missed_payment_flag"] = (np.random.rand(len(df)) < probs).astype(int)

    return df


def add_emi_to_income_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    EMI-to-income ratio by user-month.
    Debt spiral users worsen month over month.
    """
    df = df.copy()
    df["month_index"] = (
        (df["date"].dt.year - df["date"].dt.year.min()) * 12
        + (df["date"].dt.month - df["date"].dt.month.min())
    )

    monthly_emi = (
        df[df["category"] == "emi"]
        .groupby(["user_id", "year_month"], as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "monthly_emi_amount"})
    )

    df = df.merge(monthly_emi, on=["user_id", "year_month"], how="left")
    df["monthly_emi_amount"] = df["monthly_emi_amount"].fillna(0)

    df["emi_to_income_ratio"] = df["monthly_emi_amount"] / df["monthly_income"]

    debt_spiral_mask = df["archetype"] == "debt_spiral"
    max_month_index = max(df["month_index"].max(), 1)
    progress = df["month_index"] / max_month_index

    df.loc[debt_spiral_mask, "emi_to_income_ratio"] = (
        df.loc[debt_spiral_mask, "emi_to_income_ratio"] * (1 + 0.35 * progress[debt_spiral_mask])
    )

    df["emi_to_income_ratio"] = df["emi_to_income_ratio"].clip(0, 2.0).round(4)

    return df


def add_rolling_30d_spend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rolling 30-day spend per user based on transaction date.
    """
    df = df.copy()
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)

    pieces = []
    for user_id, g in df.groupby("user_id", group_keys=False):
        g = g.sort_values("date").copy()
        g["rolling_30d_spend"] = (
            g.set_index("date")["amount"]
            .rolling("30D")
            .sum()
            .values
        )
        pieces.append(g)

    out = pd.concat(pieces, ignore_index=True)
    out["rolling_30d_spend"] = out["rolling_30d_spend"].round(2)

    return out


def clean_and_order_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Restore merchant/is_essential consistency only where category changed earlier and merchant is clearly invalid
    # We leave most merchant noise alone because imperfect data is realistic.

    cols = [
        "user_id",
        "date",
        "amount",
        "merchant",
        "category",
        "is_essential",
        "archetype",
        "monthly_income",
        "credit_limit",
        "monthly_spend_ratio",
        "credit_utilization",
        "missed_payment_flag",
        "emi_to_income_ratio",
        "rolling_30d_spend",
        "year_month",
    ]

    df = df[cols].sort_values(["user_id", "date"]).reset_index(drop=True)
    return df


def validate(df: pd.DataFrame) -> None:
    print("\n--- VALIDATION ---")
    print(f"Rows: {len(df):,}")
    print(f"Users: {df['user_id'].nunique():,}")
    print("\nMissing values:")
    print(df.isna().mean().sort_values(ascending=False).round(4).head(10))

    print("\nmissed_payment_flag mean:")
    print(round(df["missed_payment_flag"].mean(), 4))

    print("\ncredit_utilization summary:")
    print(df["credit_utilization"].describe().round(4))

    print("\nemi_to_income_ratio summary:")
    print(df["emi_to_income_ratio"].describe().round(4))

    print("\nrolling_30d_spend summary:")
    print(df["rolling_30d_spend"].describe().round(2))

    print("\nCategory distribution:")
    print(df["category"].value_counts(normalize=True).round(3))


def main() -> None:
    print("Loading raw transactions...")
    df = pd.read_parquet(RAW_PATH)

    print("Assigning user financial profiles...")
    df = assign_user_profiles(df)

    print("Applying mid-dataset behavioural shift cohort...")
    df = apply_behavioral_shift(df, shift_user_frac=0.12)

    print("Injecting 3% miscategorisation...")
    df = inject_miscategorisation(df, frac=0.03)

    print("Injecting 1.5% duplicates...")
    df = inject_duplicates(df, frac=0.015)

    print("Injecting data gaps for subset of users...")
    df = inject_data_gaps(df, user_frac=0.08, drop_frac_range=(0.15, 0.35))

    print("Adding monthly spend ratio...")
    df = add_month_features(df)

    print("Adding credit utilization...")
    df = add_credit_utilization(df)

    print("Adding missed payment flag...")
    df = add_missed_payment_flag(df)

    print("Adding EMI-to-income ratio...")
    df = add_emi_to_income_ratio(df)

    print("Adding rolling 30-day spend...")
    df = add_rolling_30d_spend(df)

    print("Final cleanup...")
    df = clean_and_order_columns(df)

    validate(df)

    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved processed dataset to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()