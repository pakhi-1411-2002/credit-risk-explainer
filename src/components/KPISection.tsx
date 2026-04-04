interface KPISectionProps {
  totalSpend: number;
  essentialPct: number;
  creditUtilizationPct: number;
  riskLevel: string;
}

function KpiCard({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="text-sm text-slate-500">{label}</div>
      <div className="mt-2 text-2xl font-semibold text-slate-900">{value}</div>
    </div>
  );
}

export default function KPISection({
  totalSpend,
  essentialPct,
  creditUtilizationPct,
  riskLevel,
}: KPISectionProps) {
  return (
    <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
      <KpiCard label="Total Spend" value={`£${totalSpend.toFixed(2)}`} />
      <KpiCard label="Essential %" value={`${essentialPct.toFixed(1)}%`} />
      <KpiCard
        label="Credit Utilisation"
        value={`${creditUtilizationPct.toFixed(1)}%`}
      />
      <KpiCard
        label="Risk Level"
        value={riskLevel.charAt(0).toUpperCase() + riskLevel.slice(1)}
      />
    </div>
  );
}