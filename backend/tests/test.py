# ----- Test for the Rule Engine -----
# from rule_engine import RuleEngine

# engine = RuleEngine()

# examples = [
#     {"merchant": "Loan EMI", "category": "emi", "amount": 240.0},
#     {"merchant": "Harrods", "category": "shopping", "amount": 320.0},
#     {"merchant": "Tesco", "category": "groceries", "amount": 48.5},
#     {"merchant": "Tesco", "category": "groceries", "amount": 4.5},
#     {"merchant": "Starbucks", "category": "dining", "amount": 6.8},
#     {"merchant": "Uber", "category": "transport", "amount": 18.0},
#     {"merchant": "Amazon", "category": "shopping", "amount": 14.0},
# ]

# for tx in examples:
#     result = engine.classify(tx)
#     print(tx)
#     print(result)
#     print("-" * 40)

# ----- Test for the Classifier Training Pipeline -----
# from pathlib import Path
# import joblib
# from train_classifier import CombinedClassifier

# MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "combined_classifier.joblib"

# print("Model path:", MODEL_PATH)
# print("Exists:", MODEL_PATH.exists())

# clf = joblib.load(MODEL_PATH)

# samples = [
#     {"merchant": "Loan EMI", "category": "emi", "amount": 250},
#     {"merchant": "Harrods", "category": "shopping", "amount": 400},
#     {
#         "merchant": "Amazon",
#         "category": "shopping",
#         "amount": 22,
#         "monthly_spend_ratio": 0.08,
#         "credit_utilization": 0.41,
#         "missed_payment_flag": 0,
#         "emi_to_income_ratio": 0.12,
#         "rolling_30d_spend": 640,
#         "archetype": "impulse_buyer",
#         "is_weekend": 1,
#         "day_of_month": 3,
#         "month": 12,
#     },
# ]

# for s in samples:
#     print(clf.classify(s))

from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "combined_classifier.joblib"

clf = joblib.load(MODEL_PATH)

samples = [
    # Rule-engine cases
    {"merchant": "Loan EMI", "category": "emi", "amount": 250},
    {"merchant": "Harrods", "category": "shopping", "amount": 400},
    {"merchant": "Tesco", "category": "groceries", "amount": 55},
    {"merchant": "Tesco", "category": "groceries", "amount": 4.5},

    # Likely ML fallback cases
    {
        "merchant": "Amazon",
        "category": "shopping",
        "amount": 22,
        "monthly_spend_ratio": 0.08,
        "credit_utilization": 0.41,
        "missed_payment_flag": 0,
        "emi_to_income_ratio": 0.12,
        "rolling_30d_spend": 640,
        "archetype": "impulse_buyer",
        "is_weekend": 1,
        "day_of_month": 3,
        "month": 12,
    },
    {
        "merchant": "Uber",
        "category": "transport",
        "amount": 18,
        "monthly_spend_ratio": 0.03,
        "credit_utilization": 0.22,
        "missed_payment_flag": 0,
        "emi_to_income_ratio": 0.05,
        "rolling_30d_spend": 210,
        "archetype": "healthy",
        "is_weekend": 0,
        "day_of_month": 14,
        "month": 4,
    },
    {
        "merchant": "Starbucks",
        "category": "dining",
        "amount": 9,
        "monthly_spend_ratio": 0.02,
        "credit_utilization": 0.35,
        "missed_payment_flag": 0,
        "emi_to_income_ratio": 0.09,
        "rolling_30d_spend": 320,
        "archetype": "impulse_buyer",
        "is_weekend": 1,
        "day_of_month": 7,
        "month": 11,
    },
]

for i, s in enumerate(samples, start=1):
    result = clf.classify(s)
    print(f"\nSample {i}")
    print("Input :", s)
    print("Output:", result)