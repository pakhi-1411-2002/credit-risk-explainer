import {
    Bar,
    BarChart,
    CartesianGrid,
    Legend,
    ResponsiveContainer,
    Tooltip,
    XAxis,
    YAxis,
} from "recharts";

const CATEGORY_COLORS: Record<string, string> = {
  groceries: "#22c55e",
  dining: "#f59e0b",
  shopping: "#6366f1",
  entertainment: "#ec4899",
  transport: "#0ea5e9",
  utilities: "#64748b",
  healthcare: "#ef4444",
  rent: "#14b8a6",
  emi: "#8b5cf6",
  travel: "#f97316",
  luxury: "#e11d48",
  education: "#10b981",
};

interface CategorySpendStackedBarProps {
  data: Array<Record<string, string | number>>;
  categories: string[];
}

export default function CategorySpendStackedBar({
  data,
  categories,
}: CategorySpendStackedBarProps) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 text-sm font-medium text-slate-500">
        Spend by Category Over Time
      </div>
      <div style={{ height: 360 }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="month" />
            <YAxis />
            <Tooltip formatter={(value) => `£${Number(value).toFixed(2)}`} />
            <Legend />
            {categories.map((category) => (
                <Bar
                    key={category}
                    dataKey={category}
                    stackId="spend"
                    fill={CATEGORY_COLORS[category] || "#94a3b8"}
                />
                ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}