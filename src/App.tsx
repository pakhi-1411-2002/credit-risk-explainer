import { useEffect, useMemo, useState } from "react";
import {
  fetchAnalyticsSummary,
  fetchUserScore,
  fetchUserTips,
  fetchUserTransactions,
} from "./api/client";
import CreditScoreGauge from "./components/CreditScoreGauge";
import CsvUploadCard from "./components/CsvUploadCard";
import KPISection from "./components/KPISection";
import MonthlySpendTrend from "./components/MonthlySpendTrend";
import NeedsVsWantsDonut from "./components/NeedsVsWantsDonuts";
import UserSelector from "./components/UserSelector";
import CategorySpendStackedBar from "./components/CategorySpendStackedBar";
import SpendingHeatmap from "./components/SpendingHeatmap";
import BudgetVsActualBar from "./components/BudgetVsActualBar";
import DateRangeFilter from "./components/DateRangeFilter";
import type {
  AnalyticsSummaryResponse,
  CoachingTip,
  TransactionRecord,
  UserScoreResponse,
} from "./types";

function groupMonthlySpend(transactions: TransactionRecord[]) {
  const totals = new Map<string, number>();

  for (const tx of transactions) {
    const month = tx.date.slice(0, 7);
    totals.set(month, (totals.get(month) ?? 0) + Number(tx.amount));
  }

  return Array.from(totals.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([month, amount]) => ({ month, amount: Number(amount.toFixed(2)) }));
}

function detectEssential(tx: TransactionRecord) {
  if (tx.label === "essential") return true;
  if (tx.label === "non_essential") return false;
  if (typeof tx.is_essential === "number") return tx.is_essential === 1;
  return false;
}

function filterTransactionsByDate(
  transactions: TransactionRecord[],
  startDate: string,
  endDate: string
) {
  return transactions.filter((tx) => {
    if (startDate && tx.date < startDate) return false;
    if (endDate && tx.date > endDate) return false;
    return true;
  });
}

function buildCategorySpendStackedData(transactions: TransactionRecord[]) {
  const byMonth = new Map<string, Record<string, string | number>>();

  for (const tx of transactions) {
    const month = tx.date.slice(0, 7);

    if (!byMonth.has(month)) {
      byMonth.set(month, { month });
    }

    const row = byMonth.get(month)!;
    const category = tx.category || "unknown";
    row[category] = Number(row[category] ?? 0) + Number(tx.amount);
  }

  const data = Array.from(byMonth.values()).sort((a, b) =>
    String(a.month).localeCompare(String(b.month))
  );

  const categories = Array.from(
    new Set(transactions.map((tx) => tx.category).filter(Boolean))
  ).sort();

  return { data, categories };
}

function buildHeatmapData(transactions: TransactionRecord[]) {
  const dayNames = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const normalizedDays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

  const map = new Map<string, number>();

  for (const tx of transactions) {
    const date = new Date(tx.date);
    const jsDay = date.getDay();
    const day = dayNames[jsDay];
    const hour = typeof tx.hour_of_day === "number" ? tx.hour_of_day : 12;

    const key = `${day}-${hour}`;
    map.set(key, (map.get(key) ?? 0) + Number(tx.amount));
  }

  const data: Array<{ day: string; hour: number; amount: number }> = [];

  for (const day of normalizedDays) {
    for (let hour = 0; hour < 24; hour++) {
      data.push({
        day,
        hour,
        amount: Number((map.get(`${day}-${hour}`) ?? 0).toFixed(2)),
      });
    }
  }

  return data;
}

function buildBudgetVsActualData(transactions: TransactionRecord[]) {
  const actualByCategory = new Map<string, number>();

  for (const tx of transactions) {
    const category = tx.category || "unknown";
    actualByCategory.set(
      category,
      (actualByCategory.get(category) ?? 0) + Number(tx.amount)
    );
  }

  // simple demo budgets
  const budgetRatios: Record<string, number> = {
    groceries: 0.95,
    dining: 0.75,
    shopping: 0.70,
    entertainment: 0.70,
    transport: 0.90,
    utilities: 1.0,
    healthcare: 0.95,
    rent: 1.0,
    emi: 1.0,
    travel: 0.80,
    luxury: 0.60,
    education: 0.90,
  };

  return Array.from(actualByCategory.entries())
    .map(([category, actual]) => {
      const ratio = budgetRatios[category] ?? 0.85;
      return {
        category,
        actual: Number(actual.toFixed(2)),
        budget: Number((actual * ratio).toFixed(2)),
      };
    })
    .sort((a, b) => b.actual - a.actual)
    .slice(0, 8);
}

export default function App() {
  const [userId, setUserId] = useState("");
  const [transactions, setTransactions] = useState<TransactionRecord[]>([]);
  const [score, setScore] = useState<UserScoreResponse | null>(null);
  const [tips, setTips] = useState<CoachingTip[]>([]);
  const [analytics, setAnalytics] = useState<AnalyticsSummaryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");

  const minDate = useMemo(() => {
    if (!transactions.length) return "";
    return [...transactions].sort((a, b) => a.date.localeCompare(b.date))[0].date;
  }, [transactions]);

  const maxDate = useMemo(() => {
    if (!transactions.length) return "";
    return [...transactions].sort((a, b) => b.date.localeCompare(a.date))[0].date;
  }, [transactions]);

  const filteredTransactions = useMemo(
    () => filterTransactionsByDate(transactions, startDate, endDate),
    [transactions, startDate, endDate]
  );

  async function loadDashboardData(activeUserId: string) {
    try {
      setLoading(true);
      setError("");

      const [transactionsRes, scoreRes, tipsRes] = await Promise.all([
        fetchUserTransactions(activeUserId),
        fetchUserScore(activeUserId),
        fetchUserTips(activeUserId),
      ]);

      setTransactions(transactionsRes.transactions);
      setScore(scoreRes);
      setTips(tipsRes.tips);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard data");
      setTransactions([]);
      setScore(null);
      setTips([]);
    } finally {
      setLoading(false);
    }
  }

  async function loadAnalytics() {
    try {
      const summary = await fetchAnalyticsSummary();
      setAnalytics(summary);
    } catch {
      setAnalytics(null);
    }
  }

  useEffect(() => {
    if (!userId.trim()) return;
    loadDashboardData(userId);
  }, [userId]);

  useEffect(() => {
    loadAnalytics();
  }, []);

  const totalSpend = useMemo(
    () => filteredTransactions.reduce((sum, tx) => sum + Number(tx.amount), 0),
    [filteredTransactions]
);

  const essentialAmount = useMemo(
  () =>
    filteredTransactions
      .filter((tx) => detectEssential(tx))
      .reduce((sum, tx) => sum + Number(tx.amount), 0),
  [filteredTransactions]
  );

  const nonEssentialAmount = useMemo(
    () =>
      filteredTransactions
        .filter((tx) => !detectEssential(tx))
        .reduce((sum, tx) => sum + Number(tx.amount), 0),
    [filteredTransactions]
  );

  const essentialPct = totalSpend > 0 ? (essentialAmount / totalSpend) * 100 : 0;

  const monthlyTrend = useMemo(
    () => groupMonthlySpend(filteredTransactions),
    [filteredTransactions]
  );

  const stackedCategoryData = useMemo(
    () => buildCategorySpendStackedData(filteredTransactions),
  [filteredTransactions]
);

  const heatmapData = useMemo(
    () => buildHeatmapData(filteredTransactions),
    [filteredTransactions]
  );

  const budgetVsActualData = useMemo(
    () => buildBudgetVsActualData(filteredTransactions),
    [filteredTransactions]
  );

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <div className="mx-auto max-w-7xl p-6">
        <div className="mb-6 flex flex-col gap-2">
          <h1 className="text-3xl font-bold">Credit Risk Explainer Dashboard</h1>
          {/* <div className = "rounded-xl bg-red-500 p-4 text-white">Tailwind test</div> */}
          <p className="text-sm text-slate-600">
            Upload one CSV, select a user, and view credit score, risk, spend mix, and coaching tips.
          </p>
        </div>

        <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <CsvUploadCard
              onUploaded={(uploadedUserId) => {
                setUserId(uploadedUserId);
                loadAnalytics();
              }}
            />
          </div>
          <UserSelector userId={userId} onChange={setUserId} />
        </div>

        {error && (
          <div className="mb-6 rounded-2xl border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            {error}
          </div>
        )}

        <div className="mb-6">
          <KPISection
            totalSpend={totalSpend}
            essentialPct={essentialPct}
            creditUtilizationPct={(score?.summary.credit_utilization ?? 0) * 100}
            riskLevel={score?.risk_level ?? "low"}
          />
        </div>

        <div className="mb-6">
          <DateRangeFilter
            startDate={startDate}
            endDate={endDate}
            minDate={minDate}
            maxDate={maxDate}
            onChangeStart={setStartDate}
            onChangeEnd={setEndDate}
            onClear={() => {
              setStartDate("");
              setEndDate("");
            }}
          />
        </div>

        <div className="mb-6 grid grid-cols-1 gap-6 xl:grid-cols-3">
          <div className="xl:col-span-1">
            <CreditScoreGauge score={score?.score ?? 0} />
          </div>
          <div className="xl:col-span-2 grid grid-cols-1 gap-6 lg:grid-cols-2">
            <NeedsVsWantsDonut
              essentialAmount={essentialAmount}
              nonEssentialAmount={nonEssentialAmount}
            />
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="mb-4 text-sm font-medium text-slate-500">Risk Flags & Tips</div>

              {loading ? (
                <div className="text-sm text-slate-500">Loading...</div>
              ) : (
                <div className="space-y-3">
                  {score?.flags?.length ? (
                    score.flags.map((flag) => (
                      <div
                        key={flag.code}
                        className="rounded-xl border border-slate-200 bg-slate-50 p-3"
                      >
                        <div className="font-medium">{flag.title}</div>
                        <div className="mt-1 text-sm text-slate-600">{flag.message}</div>
                      </div>
                    ))
                  ) : (
                    <div className="text-sm text-slate-500">No active risk flags.</div>
                  )}

                  {tips.slice(0, 3).map((tip) => (
                    <div
                      key={tip.tip_id}
                      className="rounded-xl border border-slate-200 bg-white p-3"
                    >
                      <div className="font-medium">{tip.title}</div>
                      <div className="mt-1 text-sm text-slate-600">{tip.message}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="mb-6 grid grid-cols-1 gap-6 xl:grid-cols-2">
          <CategorySpendStackedBar
            data={stackedCategoryData.data}
            categories={stackedCategoryData.categories}
          />
          <BudgetVsActualBar data={budgetVsActualData} />
        </div>

        <div className="mb-6">
          <SpendingHeatmap data={heatmapData} />
        </div>

        <div className="mb-6">
          <MonthlySpendTrend data={monthlyTrend} />
        </div>

        <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="mb-4 text-sm font-medium text-slate-500">Recent Transactions</div>
            <div className="max-h-[420px] overflow-auto">
              <table className="min-w-full text-sm">
                <thead className="sticky top-0 bg-white">
                  <tr className="border-b border-slate-200 text-left text-slate-500">
                    <th className="px-2 py-3">Date</th>
                    <th className="px-2 py-3">Merchant</th>
                    <th className="px-2 py-3">Category</th>
                    <th className="px-2 py-3">Amount</th>
                    <th className="px-2 py-3">Label</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredTransactions.slice(0, 20).map((tx, idx) => (
                    <tr key={`${tx.date}-${tx.merchant}-${idx}`} className="border-b border-slate-100">
                      <td className="px-2 py-3">{tx.date}</td>
                      <td className="px-2 py-3">{tx.merchant}</td>
                      <td className="px-2 py-3">{tx.category}</td>
                      <td className="px-2 py-3">£{Number(tx.amount).toFixed(2)}</td>
                      <td className="px-2 py-3">
                        {tx.label ??
                          (tx.is_essential === 1 ? "essential" : "non_essential")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {!filteredTransactions.length && !loading && (
                <div className="py-6 text-sm text-slate-500">
                  No transactions loaded yet.
                </div>
              )}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="mb-4 text-sm font-medium text-slate-500">Portfolio Summary</div>
            {analytics ? (
              <div className="grid grid-cols-2 gap-4 text-sm">
                <div className="rounded-xl bg-slate-50 p-4">
                  <div className="text-slate-500">Total Users</div>
                  <div className="mt-1 text-xl font-semibold">{analytics.total_users}</div>
                </div>
                <div className="rounded-xl bg-slate-50 p-4">
                  <div className="text-slate-500">Total Transactions</div>
                  <div className="mt-1 text-xl font-semibold">
                    {analytics.total_transactions}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-4">
                  <div className="text-slate-500">Avg Risk Score</div>
                  <div className="mt-1 text-xl font-semibold">
                    {analytics.avg_risk_score.toFixed(1)}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-4">
                  <div className="text-slate-500">Avg Credit Utilisation</div>
                  <div className="mt-1 text-xl font-semibold">
                    {(analytics.avg_credit_utilization * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-sm text-slate-500">
                Upload at least one CSV to populate summary metrics.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}