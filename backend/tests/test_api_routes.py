from fastapi.testclient import TestClient
import pandas as pd
import io
from main import app


client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_csv_rejects_non_csv():
    response = client.post(
        "/upload-transactions-csv",
        files={"file": ("demo.txt", b"not-a-csv", "text/plain")},
    )
    assert response.status_code == 400


def test_upload_csv_accepts_valid_csv():
    df = pd.DataFrame([
        {
            "user_id": "U9999",
            "date": "2025-02-10",
            "amount": 45.0,
            "merchant": "Tesco",
            "category": "groceries",
            "monthly_spend_ratio": 0.05,
            "credit_utilization": 0.31,
            "missed_payment_flag": 0,
            "emi_to_income_ratio": 0.18,
            "rolling_30d_spend": 820.0,
            "archetype": "healthy",
            "is_weekend": 0,
            "day_of_month": 10,
            "month": 2,
        }
    ])

    csv_bytes = io.BytesIO()
    df.to_csv(csv_bytes, index=False)
    csv_bytes.seek(0)

    response = client.post(
        "/upload-transactions-csv",
        files={"file": ("demo.csv", csv_bytes.getvalue(), "text/csv")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == "U9999"
    assert body["rows_loaded"] == 1