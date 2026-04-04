from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import pandas as pd
from jinja2 import Template


SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"


@dataclass
class CoachingTip:
    tip_id: str
    flag_code: str
    severity: str
    title: str
    message: str
    potential_savings_gbp: float
    action_category: str


class TipGenerator:
    """
    Template-based coaching tip generator.

    Input:
    - classified transactions dataframe
    - score_result from CreditRiskScore.score_user()

    Output:
    - list of structured coaching tips
    """

    def __init__(self) -> None:
        self.templates = self._build_templates()

    def generate_tips(
        self,
        transactions: pd.DataFrame,
        score_result: dict[str, Any],
    ) -> list[dict[str, Any]]:
        df = transactions.copy()
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])

        flags = score_result.get("flags", [])
        tips: list[CoachingTip] = []

        for flag in flags:
            flag_code = flag["code"]
            severity = flag["severity"]

            context = self._build_context(
                df=df,
                score_result=score_result,
                flag=flag,
            )

            candidate_templates = self.templates.get(flag_code, {}).get(severity, [])
            if not candidate_templates:
                continue

            rendered_tips = []
            for idx, item in enumerate(candidate_templates, start=1):
                title = Template(item["title"]).render(**context)
                message = Template(item["message"]).render(**context)

                rendered_tips.append(
                    CoachingTip(
                        tip_id=f"{flag_code}_{severity}_{idx}",
                        flag_code=flag_code,
                        severity=severity,
                        title=title,
                        message=message,
                        potential_savings_gbp=round(float(context.get("potential_savings_gbp", 0.0)), 2),
                        action_category=item["action_category"],
                    )
                )

            # return up to 2 tips per flag to avoid flooding the UI
            tips.extend(rendered_tips[:2])

        return [asdict(tip) for tip in tips]

    def _build_context(
        self,
        df: pd.DataFrame,
        score_result: dict[str, Any],
        flag: dict[str, Any],
    ) -> dict[str, Any]:
        summary = score_result.get("summary", {})

        current_month = self._latest_month(df)
        previous_month = self._previous_month(df)

        dining_current = self._monthly_category_spend(df, current_month, "dining")
        dining_previous = self._monthly_category_spend(df, previous_month, "dining")

        shopping_current = self._monthly_category_spend(df, current_month, "shopping")
        entertainment_current = self._monthly_category_spend(df, current_month, "entertainment")
        luxury_current = self._monthly_category_spend(df, current_month, "luxury")
        groceries_current = self._monthly_category_spend(df, current_month, "groceries")
        transport_current = self._monthly_category_spend(df, current_month, "transport")

        non_essential_current = self._monthly_non_essential_spend(df, current_month)
        non_essential_previous = self._monthly_non_essential_spend(df, previous_month)

        monthly_income = self._latest_value(df, "monthly_income")
        credit_limit = self._latest_value(df, "credit_limit")
        emi_to_income_ratio = summary.get("emi_to_income_ratio", 0.0)
        credit_utilization = summary.get("credit_utilization", 0.0)
        missed_payments_90d = summary.get("missed_payments_90d", 0)
        non_essential_spend_mom_change = summary.get("non_essential_spend_mom_change", 0.0)

        dining_multiple = self._safe_ratio(dining_current, dining_previous)
        meal_swaps = max(2, round(dining_current / 8)) if dining_current > 0 else 2

        potential_savings_gbp = self._estimate_savings(
            flag_code=flag["code"],
            dining_current=dining_current,
            shopping_current=shopping_current,
            entertainment_current=entertainment_current,
            luxury_current=luxury_current,
            non_essential_current=non_essential_current,
            emi_to_income_ratio=emi_to_income_ratio,
            monthly_income=monthly_income,
            credit_utilization=credit_utilization,
            credit_limit=credit_limit,
        )

        return {
            "user_id": self._latest_user_id(df),
            "score": score_result.get("score", 100),
            "risk_level": score_result.get("risk_level", "low"),
            "flag_code": flag["code"],
            "severity": flag["severity"],
            "flag_value": flag.get("value", 0),
            "flag_threshold": flag.get("threshold", 0),

            "credit_utilization_pct": round(credit_utilization * 100, 1),
            "credit_limit_gbp": round(credit_limit, 2),
            "credit_balance_estimate_gbp": round((credit_utilization * credit_limit), 2),

            "missed_payments_90d": missed_payments_90d,

            "emi_to_income_pct": round(emi_to_income_ratio * 100, 1),
            "monthly_income_gbp": round(monthly_income, 2),
            "estimated_emi_gbp": round(emi_to_income_ratio * monthly_income, 2),

            "non_essential_spend_mom_change_pct": round(non_essential_spend_mom_change * 100, 1),
            "non_essential_current_gbp": round(non_essential_current, 2),
            "non_essential_previous_gbp": round(non_essential_previous, 2),

            "dining_current_gbp": round(dining_current, 2),
            "dining_previous_gbp": round(dining_previous, 2),
            "dining_multiple": round(dining_multiple, 1),

            "shopping_current_gbp": round(shopping_current, 2),
            "entertainment_current_gbp": round(entertainment_current, 2),
            "luxury_current_gbp": round(luxury_current, 2),
            "groceries_current_gbp": round(groceries_current, 2),
            "transport_current_gbp": round(transport_current, 2),

            "meal_swaps": meal_swaps,
            "potential_savings_gbp": round(potential_savings_gbp, 2),
        }

    def _estimate_savings(
        self,
        flag_code: str,
        dining_current: float,
        shopping_current: float,
        entertainment_current: float,
        luxury_current: float,
        non_essential_current: float,
        emi_to_income_ratio: float,
        monthly_income: float,
        credit_utilization: float,
        credit_limit: float,
    ) -> float:
        if "credit_utilization" in flag_code:
            target_balance_reduction = max(0.0, (credit_utilization - 0.30) * credit_limit)
            return max(10.0, target_balance_reduction * 0.35)

        if "missed_payments" in flag_code:
            return max(15.0, monthly_income * 0.03)

        if "emi_to_income" in flag_code:
            target_emi_reduction = max(0.0, (emi_to_income_ratio - 0.40) * monthly_income)
            return max(20.0, target_emi_reduction * 0.50)

        if "non_essential_spike" in flag_code:
            return max(10.0, non_essential_current * 0.20)

        # generic fallback
        return max(10.0, dining_current * 0.30 + shopping_current * 0.15 + entertainment_current * 0.20 + luxury_current * 0.10)

    def _latest_month(self, df: pd.DataFrame) -> str | None:
        if df.empty or "date" not in df.columns:
            return None
        return df["date"].dt.to_period("M").astype(str).max()

    def _previous_month(self, df: pd.DataFrame) -> str | None:
        if df.empty or "date" not in df.columns:
            return None

        months = sorted(df["date"].dt.to_period("M").astype(str).unique())
        if len(months) < 2:
            return None
        return months[-2]

    def _monthly_category_spend(self, df: pd.DataFrame, year_month: str | None, category: str) -> float:
        if df.empty or year_month is None:
            return 0.0

        working = df.copy()
        working["year_month"] = working["date"].dt.to_period("M").astype(str)

        subset = working[
            (working["year_month"] == year_month) &
            (working["category"] == category)
        ]

        return float(subset["amount"].sum()) if not subset.empty else 0.0

    def _monthly_non_essential_spend(self, df: pd.DataFrame, year_month: str | None) -> float:
        if df.empty or year_month is None:
            return 0.0

        working = df.copy()
        working["year_month"] = working["date"].dt.to_period("M").astype(str)

        label_col = None
        for candidate in ["label", "predicted_label", "rule_label"]:
            if candidate in working.columns:
                label_col = candidate
                break

        if label_col:
            subset = working[
                (working["year_month"] == year_month) &
                (working[label_col] == "non_essential")
            ]
        elif "is_essential" in working.columns:
            subset = working[
                (working["year_month"] == year_month) &
                (working["is_essential"] == 0)
            ]
        else:
            return 0.0

        return float(subset["amount"].sum()) if not subset.empty else 0.0

    def _latest_value(self, df: pd.DataFrame, col: str) -> float:
        if df.empty or col not in df.columns:
            return 0.0

        valid = df[col].dropna()
        if valid.empty:
            return 0.0

        return float(valid.iloc[-1])

    def _latest_user_id(self, df: pd.DataFrame) -> str | None:
        if df.empty or "user_id" not in df.columns:
            return None
        return str(df["user_id"].iloc[-1])

    def _safe_ratio(self, current: float, previous: float) -> float:
        if previous <= 0:
            return 0.0 if current <= 0 else 2.0
        return current / previous

    def _build_templates(self) -> dict[str, dict[str, list[dict[str, str]]]]:
        return {
            "credit_utilization_watch": {
                "info": [
                    {
                        "title": "Trim your revolving balance before it snowballs",
                        "message": "Your credit utilisation is {{ credit_utilization_pct }}%. It has not crossed the danger zone yet, but paying down even £{{ potential_savings_gbp }} this cycle would give you more breathing room.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Create headroom on your credit line",
                        "message": "You are using roughly £{{ credit_balance_estimate_gbp }} of your available credit. Shifting just £{{ potential_savings_gbp }} away from discretionary spend can keep utilisation from climbing further.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Pause one optional purchase this week",
                        "message": "Your utilisation is creeping up at {{ credit_utilization_pct }}%. Skip one non-essential purchase this week and redirect around £{{ potential_savings_gbp }} to your card balance.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Protect your score early",
                        "message": "Utilisation tends to hurt before it feels urgent. You still have time to correct it now by paying down about £{{ potential_savings_gbp }} this month.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Hold the line on card usage",
                        "message": "At {{ credit_utilization_pct }}% utilisation, the smartest move is to stop adding avoidable spend for a few days and free up around £{{ potential_savings_gbp }} for repayment.",
                        "action_category": "credit"
                    },
                ]
            },

            "credit_utilization_elevated": {
                "warning": [
                    {
                        "title": "Your credit utilisation is above the healthy zone",
                        "message": "You are using {{ credit_utilization_pct }}% of your available credit. Try cutting £{{ potential_savings_gbp }} from non-essential spend and pushing that amount toward repayment this month.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Reduce card pressure this month",
                        "message": "Your balance is high enough to raise risk. A focused paydown of about £{{ potential_savings_gbp }} would move you closer to the safer 30% range.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Do a 7-day spending freeze on wants",
                        "message": "Because utilisation is already at {{ credit_utilization_pct }}%, pause shopping, takeaways, and entertainment for one week. That alone could free up roughly £{{ potential_savings_gbp }}.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Pay the card before adding more spend",
                        "message": "At this utilisation level, every avoidable swipe makes recovery harder. Redirect at least £{{ potential_savings_gbp }} into balance reduction before making any new discretionary purchase.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Use income, not credit, for the next few purchases",
                        "message": "Your current credit use is elevated. Keep upcoming costs on cash or debit where possible and aim to reduce card balance by £{{ potential_savings_gbp }}.",
                        "action_category": "credit"
                    },
                ]
            },

            "credit_utilization_high": {
                "critical": [
                    {
                        "title": "High credit utilisation needs immediate action",
                        "message": "Your utilisation is {{ credit_utilization_pct }}%, which is well above the healthy threshold. Cut discretionary spend now and redirect at least £{{ potential_savings_gbp }} to debt repayment.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Stop adding new card spend this week",
                        "message": "You are using roughly £{{ credit_balance_estimate_gbp }} of your credit line. Freeze optional purchases and free up at least £{{ potential_savings_gbp }} to bring the balance down.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Treat this like a balance-reduction sprint",
                        "message": "Your card usage is in a risky zone. For the next 14 days, avoid non-essential spending and target a repayment of £{{ potential_savings_gbp }} or more.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Your margin for error is thin right now",
                        "message": "At {{ credit_utilization_pct }}% utilisation, one bad week can push things further. Pull back hard on wants and carve out £{{ potential_savings_gbp }} for repayment immediately.",
                        "action_category": "credit"
                    },
                    {
                        "title": "Cut the balance before it compounds",
                        "message": "This level of utilisation can become expensive fast. Remove at least £{{ potential_savings_gbp }} from spending this month and put it straight toward your card.",
                        "action_category": "credit"
                    },
                ]
            },

            "missed_payments_info": {
                "info": [
                    {
                        "title": "One missed payment is a warning shot",
                        "message": "You missed {{ missed_payments_90d }} payment in the last 90 days. Set an autopay floor or reminder today so this does not turn into a pattern.",
                        "action_category": "payments"
                    },
                    {
                        "title": "Prevent a repeat miss next month",
                        "message": "A single missed payment may be fixable, but not if it repeats. Put aside around £{{ potential_savings_gbp }} as a payment buffer this month.",
                        "action_category": "payments"
                    },
                    {
                        "title": "Build a tiny payment safety cushion",
                        "message": "Even a small reserve helps. Ring-fence £{{ potential_savings_gbp }} so your next due payment is protected.",
                        "action_category": "payments"
                    },
                    {
                        "title": "Make due dates harder to miss",
                        "message": "One miss in 90 days is enough to tighten your system. Add a calendar reminder and keep £{{ potential_savings_gbp }} available near your due date.",
                        "action_category": "payments"
                    },
                    {
                        "title": "Fix the process, not just the payment",
                        "message": "A payment miss is often a systems problem. Automate the minimum and create a buffer of about £{{ potential_savings_gbp }} to avoid another slip.",
                        "action_category": "payments"
                    },
                ]
            },

            "missed_payments_warning": {
                "warning": [
                    {
                        "title": "Multiple missed payments are now a real risk signal",
                        "message": "You have {{ missed_payments_90d }} missed payments in the last 90 days. Build a payment buffer of at least £{{ potential_savings_gbp }} and prioritise bills before discretionary spend.",
                        "action_category": "payments"
                    },
                    {
                        "title": "You need a bill-first reset this month",
                        "message": "Two or more missed payments usually mean your current system is failing. Move £{{ potential_savings_gbp }} into a bills-only pot before spending on wants.",
                        "action_category": "payments"
                    },
                    {
                        "title": "Protect your next due date now",
                        "message": "With {{ missed_payments_90d }} recent misses, the next payment cannot be left to chance. Carve out £{{ potential_savings_gbp }} and turn on auto-minimum payments.",
                        "action_category": "payments"
                    },
                    {
                        "title": "Bills have to outrank everything else this week",
                        "message": "Recent payment misses are a serious sign of strain. Pause non-essential purchases until you have secured at least £{{ potential_savings_gbp }} for upcoming obligations.",
                        "action_category": "payments"
                    },
                    {
                        "title": "Stabilise cash flow before anything else",
                        "message": "Recent misses suggest your money is being allocated too late. Lock in £{{ potential_savings_gbp }} for payments before shopping, entertainment, or takeaways.",
                        "action_category": "payments"
                    },
                ]
            },

            "missed_payments_critical": {
                "critical": [
                    {
                        "title": "Repeated missed payments need immediate intervention",
                        "message": "You have {{ missed_payments_90d }} missed payments in 90 days. Cut optional spending now and secure at least £{{ potential_savings_gbp }} for urgent payment coverage.",
                        "action_category": "payments"
                    },
                    {
                        "title": "This is now a payment stability problem",
                        "message": "Three or more recent missed payments usually mean your cash flow is under real stress. Create a protected bills buffer of £{{ potential_savings_gbp }} immediately.",
                        "action_category": "payments"
                    },
                    {
                        "title": "Switch into emergency repayment mode",
                        "message": "Recent misses are happening too often. Strip back all avoidable spend this month and redirect at least £{{ potential_savings_gbp }} to your most urgent obligations.",
                        "action_category": "payments"
                    },
                    {
                        "title": "Your priority is not saving more — it is missing fewer payments",
                        "message": "Until payment stability is restored, every non-essential pound matters. Lock down at least £{{ potential_savings_gbp }} for bills and payment catch-up.",
                        "action_category": "payments"
                    },
                    {
                        "title": "The system needs a hard reset",
                        "message": "At {{ missed_payments_90d }} missed payments in 90 days, you need a stricter rule set: bill money first, wants later. Start by ring-fencing £{{ potential_savings_gbp }} now.",
                        "action_category": "payments"
                    },
                ]
            },

            "emi_to_income_info": {
                "info": [
                    {
                        "title": "Your EMI burden is rising",
                        "message": "Your EMI-to-income ratio is {{ emi_to_income_pct }}%. It has not crossed the danger line yet, but keeping £{{ potential_savings_gbp }} free each month would make repayments safer.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Protect your monthly cash flow",
                        "message": "Repayments are taking a larger share of income. Trimming even £{{ potential_savings_gbp }} from flexible spend would reduce pressure on the rest of your budget.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Do not let fixed commitments crowd out basics",
                        "message": "Your EMI load is climbing. Keep at least £{{ potential_savings_gbp }} of room in your budget so essentials stay covered after repayments.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Give your budget more room to breathe",
                        "message": "At {{ emi_to_income_pct }}%, repayments are starting to bite. Pull back on optional spend and preserve around £{{ potential_savings_gbp }} each month.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Keep fixed costs from hardening further",
                        "message": "A rising EMI burden can turn into a trap if lifestyle spending stays loose. Free up about £{{ potential_savings_gbp }} now to stay ahead of it.",
                        "action_category": "emi"
                    },
                ]
            },

            "emi_to_income_warning": {
                "warning": [
                    {
                        "title": "Your EMI burden is above the safe threshold",
                        "message": "EMIs are consuming {{ emi_to_income_pct }}% of your income. Trim discretionary spending and preserve at least £{{ potential_savings_gbp }} each month to ease repayment pressure.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Your fixed repayments are too heavy right now",
                        "message": "When more than 40% of income goes to EMI obligations, flexibility drops fast. Find £{{ potential_savings_gbp }} in cuts this month and protect that cash.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Your budget needs a tighter ceiling",
                        "message": "At {{ emi_to_income_pct }}%, your repayment load is high. Cut wants first and aim to preserve £{{ potential_savings_gbp }} from this month’s spending.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Stop letting flexible spend compete with repayments",
                        "message": "Your EMI load is already above the danger line. Pull back on shopping, dining, and entertainment until you have freed up at least £{{ potential_savings_gbp }}.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Repayment pressure is crowding out resilience",
                        "message": "A high EMI burden leaves less room for mistakes. Reducing discretionary spend by £{{ potential_savings_gbp }} would lower that pressure immediately.",
                        "action_category": "emi"
                    },
                ]
            },

            "emi_to_income_critical": {
                "critical": [
                    {
                        "title": "Your EMI burden is severely constraining your income",
                        "message": "EMIs now take {{ emi_to_income_pct }}% of your income. This is a critical pressure point. Cut optional spend immediately and free up at least £{{ potential_savings_gbp }} this month.",
                        "action_category": "emi"
                    },
                    {
                        "title": "You need maximum budget discipline right now",
                        "message": "At this EMI level, routine discretionary spending can push you into deeper strain. Strip back wants aggressively and preserve £{{ potential_savings_gbp }} or more.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Fixed repayments are dominating your cash flow",
                        "message": "Your current EMI load leaves very little flexibility. This month’s goal should be to eliminate avoidable spend and hold onto £{{ potential_savings_gbp }}.",
                        "action_category": "emi"
                    },
                    {
                        "title": "Treat this as a cash flow emergency",
                        "message": "When EMIs absorb this much income, financial resilience collapses fast. Pull back sharply on non-essential spending and secure £{{ potential_savings_gbp }} immediately.",
                        "action_category": "emi"
                    },
                    {
                        "title": "You need relief, not more lifestyle spend",
                        "message": "Your repayment load is too heavy for comfort. Lock down discretionary spending now and aim to preserve at least £{{ potential_savings_gbp }} this month.",
                        "action_category": "emi"
                    },
                ]
            },

            "non_essential_spike_info": {
                "info": [
                    {
                        "title": "Your discretionary spend is rising",
                        "message": "Non-essential spending is up {{ non_essential_spend_mom_change_pct }}% month over month. A small reset now could save around £{{ potential_savings_gbp }} before it turns into a habit.",
                        "action_category": "spending"
                    },
                    {
                        "title": "Watch this month’s wants spending",
                        "message": "Your non-essential spend is climbing. Start by trimming one or two optional purchases and aim to save roughly £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                    {
                        "title": "Pull back before the pattern hardens",
                        "message": "This month’s discretionary spending is trending up. A light correction now could free up about £{{ potential_savings_gbp }} without much pain.",
                        "action_category": "spending"
                    },
                    {
                        "title": "A mild spike is still worth correcting",
                        "message": "You are spending more on wants than last month. Cut a few low-value purchases and reclaim around £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                    {
                        "title": "Use a short reset, not a full ban",
                        "message": "Your wants spending is up, but still recoverable. Try a 3-day no-spend streak and redirect about £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                ]
            },

            "non_essential_spike_warning": {
                "warning": [
                    {
                        "title": "Your non-essential spending jumped sharply this month",
                        "message": "Non-essential spend is up {{ non_essential_spend_mom_change_pct }}% month over month. Cut back now and aim to save at least £{{ potential_savings_gbp }} over the next few weeks.",
                        "action_category": "spending"
                    },
                    {
                        "title": "This month’s wants are crowding out financial slack",
                        "message": "You spent £{{ non_essential_current_gbp }} on non-essential items this month versus £{{ non_essential_previous_gbp }} last month. Pull spending back and recover about £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                    {
                        "title": "Your spending trend needs a correction",
                        "message": "A {{ non_essential_spend_mom_change_pct }}% rise in discretionary spend is big enough to matter. Scale back takeaways, shopping, or entertainment and free up £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                    {
                        "title": "Stop the overspend before next month normalises it",
                        "message": "This month’s spike is not harmless. Reset your wants budget now and claw back around £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                    {
                        "title": "You need a temporary clamp on flexible spending",
                        "message": "A spike of this size usually comes from a few repeat behaviours. Pick the biggest category and cut enough to save £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                ]
            },

            "non_essential_spike_critical": {
                "critical": [
                    {
                        "title": "Your discretionary spend spike is now a major risk signal",
                        "message": "Non-essential spending has surged {{ non_essential_spend_mom_change_pct }}% month over month. This needs a hard reset now. Cut wants aggressively and save at least £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                    {
                        "title": "This month’s overspend is severe",
                        "message": "You spent £{{ non_essential_current_gbp }} on wants this month compared with £{{ non_essential_previous_gbp }} last month. Pull back hard and recover about £{{ potential_savings_gbp }} immediately.",
                        "action_category": "spending"
                    },
                    {
                        "title": "You need a short-term no-spend plan",
                        "message": "This level of discretionary overspend can damage recovery fast. Try a 7-day no-spend period on non-essentials and target savings of £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                    {
                        "title": "Wants spending is overpowering your budget",
                        "message": "Your non-essential spike is too large to ignore. Pause shopping, dining out, and entertainment until you have reclaimed £{{ potential_savings_gbp }}.",
                        "action_category": "spending"
                    },
                    {
                        "title": "Treat this spike as an intervention point",
                        "message": "Spending jumps of this size rarely correct themselves. Act now by removing at least £{{ potential_savings_gbp }} from this month’s wants budget.",
                        "action_category": "spending"
                    },
                ]
            },
        }