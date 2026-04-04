interface HeatmapCell {
  day: string;
  hour: number;
  amount: number;
}

interface SpendingHeatmapProps {
  data: HeatmapCell[];
}

const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const HOURS = Array.from({ length: 24 }, (_, i) => i);

function getIntensity(value: number, max: number) {
  if (max <= 0) return 0.08;
  return Math.max(0.08, value / max);
}

export default function SpendingHeatmap({ data }: SpendingHeatmapProps) {
  const maxValue = Math.max(0, ...data.map((d) => d.amount));

  const lookup = new Map<string, number>();
  for (const cell of data) {
    lookup.set(`${cell.day}-${cell.hour}`, cell.amount);
  }

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 text-sm font-medium text-slate-500">
        Spending Heatmap by Day and Hour
      </div>

      <div className="overflow-auto">
        <div className="grid min-w-[900px] grid-cols-[80px_repeat(24,minmax(28px,1fr))] gap-1 text-xs">
          <div />
          {HOURS.map((hour) => (
            <div key={hour} className="text-center text-slate-500">
              {hour}
            </div>
          ))}

          {DAYS.map((day) => (
            <>
              <div
                key={`${day}-label`}
                className="flex items-center font-medium text-slate-600"
              >
                {day}
              </div>

              {HOURS.map((hour) => {
                const amount = lookup.get(`${day}-${hour}`) ?? 0;
                const intensity = getIntensity(amount, maxValue);

                return (
                  <div
                    key={`${day}-${hour}`}
                    title={`${day} ${hour}:00 — £${amount.toFixed(2)}`}
                    className="h-8 rounded"
                    style={{
                      backgroundColor: `rgba(15, 23, 42, ${intensity})`,
                    }}
                  />
                );
              })}
            </>
          ))}
        </div>
      </div>
    </div>
  );
}