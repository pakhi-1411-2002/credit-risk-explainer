export type Severity = "info" | "warning" | "critical";
export type RiskLevel = "low" | "medium" | "high";

export interface RiskFlag {
  code: string;
  title: string;
  severity: Severity;
  triggered: boolean;
  value: number;
  threshold: number;
  message: string;
  penalty: number;
}

export interface ScoreSummary {
  credit_utilization: number;
  missed_payments_90d: number;
  emi_to_income_ratio: number;
  non_essential_spend_mom_change: number;
}

export interface UserScoreResponse {
  user_id: string | null;
  score: number;
  risk_level: RiskLevel;
  flags: RiskFlag[];
  summary: ScoreSummary;
}

export interface CoachingTip {
  tip_id: string;
  flag_code: string;
  severity: Severity;
  title: string;
  message: string;
  potential_savings_gbp: number;
  action_category: string;
}

export interface UserTipsResponse {
  user_id: string;
  tips: CoachingTip[];
}

export interface TransactionRecord {
  user_id: string;
  date: string;
  amount: number;
  merchant: string;
  category: string;
  monthly_spend_ratio?: number;
  credit_utilization?: number;
  missed_payment_flag?: number;
  emi_to_income_ratio?: number;
  rolling_30d_spend?: number;
  archetype?: string;
  is_weekend?: number;
  day_of_month?: number;
  month?: number;
  hour_of_day?: number;
  is_essential?: number;
  label?: string;
  classification_confidence?: number;
  top_contributing_features?: Array<{
    feature: string;
    display_feature?: string;
    feature_value: unknown;
    shap_value: number;
    abs_shap_value: number;
    direction: string;
  }>;
}

export interface UserTransactionsResponse {
  user_id: string;
  count: number;
  transactions: TransactionRecord[];
}

export interface AnalyticsSummaryResponse {
  total_users: number;
  total_transactions: number;
  avg_risk_score: number;
  low_risk_users: number;
  medium_risk_users: number;
  high_risk_users: number;
  avg_credit_utilization: number;
  avg_emi_to_income_ratio: number;
}

export interface UploadCSVResponse {
  message: string;
  user_id: string;
  rows_loaded: number;
}