import { PieChart, Pie, Cell, ResponsiveContainer } from "recharts";

interface CreditScoreGaugeProps {
  score: number;
}

export default function CreditScoreGauge({ score }: CreditScoreGaugeProps) {
  const clamped = Math.max(0, Math.min(100, score));
  const remainder = 100 - clamped;

  const scoreColor =
    clamped >= 70 ? "#22c55e" : clamped >= 40 ? "#f59e0b" : "#ef4444";

  const data = [
    { name: "score", value: clamped },
    { name: "remainder", value: remainder },
  ];

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-3 text-sm font-medium text-slate-500">Credit Score</div>

      <div className="relative h-64">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              dataKey="value"
              startAngle={180}
              endAngle={0}
              innerRadius={80}
              outerRadius={110}
              stroke="none"
            >
              <Cell fill={scoreColor} />
              <Cell fill="#e5e7eb" />
            </Pie>
          </PieChart>
        </ResponsiveContainer>

        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center pt-10">
          <div className="text-5xl font-bold text-slate-900">{clamped}</div>
          <div className="mt-2 text-sm text-slate-500">0–100 score</div>
        </div>
      </div>

      <div className="mt-2 flex items-center justify-center gap-4 text-xs text-slate-500">
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-green-500" />
          Low risk
        </div>
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-amber-500" />
          Medium risk
        </div>
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-red-500" />
          High risk
        </div>
      </div>
    </div>
  );
}