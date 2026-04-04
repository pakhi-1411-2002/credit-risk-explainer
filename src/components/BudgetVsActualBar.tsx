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

interface BudgetVsActualBarProps {
  data: Array<{
    category: string;
    budget: number;
    actual: number;
  }>;
}

export default function BudgetVsActualBar({ data }: BudgetVsActualBarProps) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 text-sm font-medium text-slate-500">
        Budget vs Actual
      </div>
      <div style={{ height: 360 }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="category" />
            <YAxis />
            <Tooltip formatter={(value) => `£${Number(value).toFixed(2)}`} />
            <Legend />
            <Bar dataKey="budget" name="Budget" fill="#94a3b8" />
            <Bar dataKey="actual" name="Actual" fill="#2563eb" />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}