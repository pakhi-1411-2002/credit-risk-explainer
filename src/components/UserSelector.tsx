interface UserSelectorProps {
  userId: string;
  onChange: (value: string) => void;
}

export default function UserSelector({ userId, onChange }: UserSelectorProps) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-2 text-sm font-medium text-slate-500">Active User</div>
      <input
        value={userId}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Enter user id e.g. U0001"
        className="w-full rounded-xl border border-slate-300 px-3 py-2 outline-none focus:border-slate-500"
      />
    </div>
  );
}