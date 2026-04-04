interface DateRangeFilterProps {
  startDate: string;
  endDate: string;
  minDate?: string;
  maxDate?: string;
  onChangeStart: (value: string) => void;
  onChangeEnd: (value: string) => void;
  onClear: () => void;
}

export default function DateRangeFilter({
  startDate,
  endDate,
  minDate,
  maxDate,
  onChangeStart,
  onChangeEnd,
  onClear,
}: DateRangeFilterProps) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-3 text-sm font-medium text-slate-500">Date Range</div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div>
          <label className="mb-1 block text-sm text-slate-600">Start date</label>
          <input
            type="date"
            value={startDate}
            min={minDate}
            max={endDate || maxDate}
            onChange={(e) => onChangeStart(e.target.value)}
            className="w-full rounded-xl border border-slate-300 px-3 py-2"
          />
        </div>

        <div>
          <label className="mb-1 block text-sm text-slate-600">End date</label>
          <input
            type="date"
            value={endDate}
            min={startDate || minDate}
            max={maxDate}
            onChange={(e) => onChangeEnd(e.target.value)}
            className="w-full rounded-xl border border-slate-300 px-3 py-2"
          />
        </div>

        <div className="flex items-end">
          <button
            onClick={onClear}
            className="rounded-xl border border-slate-300 px-4 py-2 text-sm font-medium text-slate-700"
          >
            Clear filter
          </button>
        </div>
      </div>
    </div>
  );
}