import type {
  AnalyticsSummaryResponse,
  UploadCSVResponse,
  UserScoreResponse,
  UserTipsResponse,
  UserTransactionsResponse,
} from "../types";

const API_BASE = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const body = await response.json();
      detail = body.detail ?? detail;
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }

  return response.json() as Promise<T>;
}

export async function uploadTransactionsCsv(file: File): Promise<UploadCSVResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE}/upload-transactions-csv`, {
    method: "POST",
    body: formData,
  });

  return handleResponse<UploadCSVResponse>(response);
}

export async function fetchUserTransactions(
  userId: string
): Promise<UserTransactionsResponse> {
  const response = await fetch(`${API_BASE}/user/${userId}/transactions`);
  return handleResponse<UserTransactionsResponse>(response);
}

export async function fetchUserScore(userId: string): Promise<UserScoreResponse> {
  const response = await fetch(`${API_BASE}/user/${userId}/score`);
  return handleResponse<UserScoreResponse>(response);
}

export async function fetchUserTips(userId: string): Promise<UserTipsResponse> {
  const response = await fetch(`${API_BASE}/user/${userId}/tips`);
  return handleResponse<UserTipsResponse>(response);
}

export async function fetchAnalyticsSummary(): Promise<AnalyticsSummaryResponse> {
  const response = await fetch(`${API_BASE}/analytics/summary`);
  return handleResponse<AnalyticsSummaryResponse>(response);
}