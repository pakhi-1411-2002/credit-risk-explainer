from __future__ import annotations

from dataclasses import dataclass
from typing import Any


ESSENTIAL = "essential"
NON_ESSENTIAL = "non_essential"
UNRESOLVED = "unresolved"


@dataclass
class RuleResult:
    label: str
    confidence: float
    rule_name: str | None
    reason: str
    resolved_by_rule: bool


class RuleEngine:
    """
    High-confidence rule engine for transaction classification.

    Output labels:
    - essential
    - non_essential
    - unresolved

    The engine should only classify when confidence is high.
    Ambiguous cases should return UNRESOLVED for downstream ML handling.
    """

    EMI_KEYWORDS = {
        "emi",
        "installment",
        "instalment",
        "loan",
        "finance",
        "repayment",
        "credit card emi",
        "car finance",
        "phone installment",
    }

    LUXURY_MERCHANTS = {
        "harrods",
        "selfridges",
        "designer boutique",
        "luxury watches",
        "rolex",
        "cartier",
        "burberry",
        "gucci",
        "prada",
        "louis vuitton",
        "chanel",
    }

    GROCERY_MERCHANTS = {
        "tesco",
        "sainsbury's",
        "sainsburys",
        "aldi",
        "lidl",
        "asda",
        "morrisons",
        "waitrose",
        "marks & spencer food",
        "coop",
        "co-op",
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

    UTILITIES_MERCHANTS = {
        "british gas",
        "thames water",
        "octopus energy",
        "council tax",
        "edf energy",
        "e.on",
        "virgin media",
        "bt",
    }

    RENT_MERCHANT_HINTS = {
        "landlord transfer",
        "property mgmt co",
        "city housing",
        "rent",
        "lettings",
    }

    HEALTHCARE_MERCHANTS = {
        "boots",
        "superdrug",
        "nhs payment",
        "local pharmacy",
        "pharmacy",
        "hospital",
        "clinic",
        "dental",
    }

    EDUCATION_MERCHANTS = {
        "udemy",
        "coursera",
        "bookshop",
        "stationery world",
        "university",
        "school fee",
        "exam fee",
    }

    TRANSPORT_MERCHANTS = {
        "tfl",
        "uber",
        "national rail",
        "bolt",
        "shell",
        "bp",
        "trainline",
    }

    DINING_MERCHANTS = {
        "mcdonald's",
        "mcdonalds",
        "kfc",
        "pret",
        "nando's",
        "nandos",
        "costa",
        "starbucks",
        "domino's",
        "dominos",
    }

    ENTERTAINMENT_MERCHANTS = {
        "netflix",
        "spotify",
        "cineworld",
        "steam",
        "apple media",
        "prime video",
        "disney+",
        "xbox",
        "playstation",
    }

    def classify(self, transaction: dict[str, Any]) -> RuleResult:
        """
        Classify a single transaction using hard-coded high-confidence rules.
        """
        normalized = self._normalize_transaction(transaction)

        category = normalized["category"]
        merchant = normalized["merchant"]
        amount = normalized["amount"]

        # Rule 1: EMI always essential
        if self._is_emi(category, merchant):
            return RuleResult(
                label=ESSENTIAL,
                confidence=0.99,
                rule_name="emi_always_essential",
                reason="EMI or loan repayment transactions are treated as essential obligations.",
                resolved_by_rule=True,
            )

        # Rule 2: luxury merchants always non-essential
        if merchant in self.LUXURY_MERCHANTS or category == "luxury":
            return RuleResult(
                label=NON_ESSENTIAL,
                confidence=0.99,
                rule_name="luxury_always_non_essential",
                reason="Luxury merchants and luxury-category purchases are treated as non-essential.",
                resolved_by_rule=True,
            )

        # Rule 3: grocery threshold logic
        grocery_result = self._apply_grocery_threshold_logic(category, merchant, amount)
        if grocery_result is not None:
            return grocery_result

        # Rule 4: rent highly likely essential
        if category == "rent" or self._contains_hint(merchant, self.RENT_MERCHANT_HINTS):
            return RuleResult(
                label=ESSENTIAL,
                confidence=0.98,
                rule_name="rent_essential",
                reason="Rent and rent-like housing payments are essential recurring obligations.",
                resolved_by_rule=True,
            )

        # Rule 5: utilities highly likely essential
        if category == "utilities" or merchant in self.UTILITIES_MERCHANTS:
            return RuleResult(
                label=ESSENTIAL,
                confidence=0.97,
                rule_name="utilities_essential",
                reason="Utility and household service payments are treated as essential.",
                resolved_by_rule=True,
            )

        # Rule 6: healthcare highly likely essential
        if category == "healthcare" or self._contains_hint(merchant, self.HEALTHCARE_MERCHANTS):
            return RuleResult(
                label=ESSENTIAL,
                confidence=0.97,
                rule_name="healthcare_essential",
                reason="Healthcare-related spending is treated as essential.",
                resolved_by_rule=True,
            )

        # Rule 7: education highly likely essential
        if category == "education" or self._contains_hint(merchant, self.EDUCATION_MERCHANTS):
            return RuleResult(
                label=ESSENTIAL,
                confidence=0.95,
                rule_name="education_essential",
                reason="Education-related spending is treated as essential.",
                resolved_by_rule=True,
            )

        # Rule 8: entertainment subscriptions are non-essential
        if category == "entertainment" or merchant in self.ENTERTAINMENT_MERCHANTS:
            return RuleResult(
                label=NON_ESSENTIAL,
                confidence=0.95,
                rule_name="entertainment_non_essential",
                reason="Entertainment subscriptions and media spend are treated as non-essential.",
                resolved_by_rule=True,
            )

        # Rule 9: dining / coffee / takeaway spend is non-essential
        if category == "dining" or merchant in self.DINING_MERCHANTS:
            return RuleResult(
                label=NON_ESSENTIAL,
                confidence=0.94,
                rule_name="dining_non_essential",
                reason="Dining and takeaway purchases are treated as discretionary spending.",
                resolved_by_rule=True,
            )

        # Rule 10: transport is usually essential at low/moderate amounts
        if category == "transport" or merchant in self.TRANSPORT_MERCHANTS:
            if amount <= 80:
                return RuleResult(
                    label=ESSENTIAL,
                    confidence=0.92,
                    rule_name="transport_essential_low_amount",
                    reason="Typical day-to-day commuting and fuel spend at moderate levels is treated as essential.",
                    resolved_by_rule=True,
                )

        # Rule 11: very small supermarket purchases can be ambiguous
        # leave them unresolved to avoid overcommitting on snacks/convenience purchases
        if merchant in self.GROCERY_MERCHANTS and amount < 8:
            return RuleResult(
                label=UNRESOLVED,
                confidence=0.0,
                rule_name="tiny_grocery_ambiguous",
                reason="Very small supermarket transactions may be convenience or mixed baskets, so they are left for ML.",
                resolved_by_rule=False,
            )

        # Rule 12: large shopping transactions are usually non-essential
        if category == "shopping" and amount >= 25:
            return RuleResult(
                label=NON_ESSENTIAL,
                confidence=0.93,
                rule_name="shopping_non_essential",
                reason="General shopping purchases above a small threshold are treated as discretionary.",
                resolved_by_rule=True,
            )

        # Leave ambiguous cases for ML
        return RuleResult(
            label=UNRESOLVED,
            confidence=0.0,
            rule_name=None,
            reason="No high-confidence rule matched; defer to ML classifier.",
            resolved_by_rule=False,
        )

    def _normalize_transaction(self, transaction: dict[str, Any]) -> dict[str, Any]:
        merchant = str(transaction.get("merchant", "") or "").strip().lower()
        category = str(transaction.get("category", "") or "").strip().lower()

        raw_amount = transaction.get("amount", 0)
        try:
            amount = float(raw_amount)
        except (TypeError, ValueError):
            amount = 0.0

        return {
            "merchant": merchant,
            "category": category,
            "amount": amount,
        }

    def _is_emi(self, category: str, merchant: str) -> bool:
        if category == "emi":
            return True

        merchant_tokens = merchant.replace("-", " ").replace("_", " ")
        return any(keyword in merchant_tokens for keyword in self.EMI_KEYWORDS)

    def _apply_grocery_threshold_logic(self, category: str, merchant: str, amount: float) -> RuleResult | None:
        """
        Grocery threshold logic:
        - known grocery merchants and grocery category
        - moderate basket sizes are essential
        - unusually high baskets are still essential but slightly lower confidence
        - tiny baskets are ambiguous
        """
        is_grocery = category == "groceries" or merchant in self.GROCERY_MERCHANTS
        if not is_grocery:
            return None

        if amount < 8:
            return RuleResult(
                label=UNRESOLVED,
                confidence=0.0,
                rule_name="grocery_tiny_basket_unresolved",
                reason="Very small grocery transactions may be convenience or mixed discretionary spend.",
                resolved_by_rule=False,
            )

        if 8 <= amount <= 150:
            return RuleResult(
                label=ESSENTIAL,
                confidence=0.97,
                rule_name="grocery_typical_basket_essential",
                reason="Typical grocery basket sizes are treated as essential household spend.",
                resolved_by_rule=True,
            )

        if 150 < amount <= 300:
            return RuleResult(
                label=ESSENTIAL,
                confidence=0.92,
                rule_name="grocery_large_basket_essential",
                reason="Large grocery baskets are still usually essential, though confidence is slightly lower.",
                resolved_by_rule=True,
            )

        # very high supermarket amounts can be mixed retail spend, leave unresolved
        return RuleResult(
            label=UNRESOLVED,
            confidence=0.0,
            rule_name="grocery_extreme_amount_unresolved",
            reason="Extremely large supermarket transactions may include mixed discretionary items.",
            resolved_by_rule=False,
        )

    def _contains_hint(self, merchant: str, hints: set[str]) -> bool:
        return any(hint in merchant for hint in hints)