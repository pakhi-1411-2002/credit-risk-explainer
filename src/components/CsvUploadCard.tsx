import { useState } from "react";
import { uploadTransactionsCsv } from "../api/client";

interface CsvUploadCardProps {
  onUploaded: (userId: string) => void;
}

export default function CsvUploadCard({ onUploaded }: CsvUploadCardProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [message, setMessage] = useState<string>("");

  async function handleUpload() {
    if (!selectedFile) return;

    try {
      setIsUploading(true);
      setMessage("");
      const result = await uploadTransactionsCsv(selectedFile);
      setMessage(`${result.message} Loaded ${result.rows_loaded} rows for ${result.user_id}.`);
      onUploaded(result.user_id);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Upload failed");
    } finally {
      setIsUploading(false);
    }
  }

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-2 text-sm font-medium text-slate-500">Upload Demo CSV</div>
      <p className="mb-4 text-sm text-slate-600">
        Upload one generated CSV with around 125 transactions for a single user.
      </p>

      <input
        type="file"
        accept=".csv"
        onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
        className="mb-4 block w-full text-sm"
      />

      <button
        onClick={handleUpload}
        disabled={!selectedFile || isUploading}
        className="rounded-xl bg-slate-900 px-4 py-2 text-sm font-medium text-white disabled:cursor-not-allowed disabled:opacity-50"
      >
        {isUploading ? "Uploading..." : "Upload CSV"}
      </button>

      {message && <div className="mt-4 text-sm text-slate-600">{message}</div>}
    </div>
  );
}