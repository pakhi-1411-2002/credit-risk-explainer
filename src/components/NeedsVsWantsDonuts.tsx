import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from "recharts";

interface NeedsVsWantsDonutProps {
  essentialAmount: number;
  nonEssentialAmount: number;
}

export default function NeedsVsWantsDonut({
  essentialAmount,
  nonEssentialAmount,
}: NeedsVsWantsDonutProps) {
  const data = [
    { name: "Needs", value: essentialAmount },
    { name: "Wants", value: nonEssentialAmount },
  ];

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 text-sm font-medium text-slate-500">Needs vs Wants</div>
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie data={data} dataKey="value" innerRadius={70} outerRadius={110}>
              <Cell fill="#22c55e" />
              <Cell fill="#f59e0b" />
            </Pie>
            <Tooltip formatter={(value) => `£${Number(value).toFixed(2)}`} />
            <Legend />
          </PieChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}