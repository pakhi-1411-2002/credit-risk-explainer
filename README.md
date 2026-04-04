# 🚀 Credit Risk Explainer: Hybrid ML + Rule-Based System with SHAP Explainability

## 📌 Overview

Traditional credit risk systems are powerful — but opaque.

They tell you *what* happened, not *why*.

This project solves that gap by building a **hybrid credit risk classification system** that:

* Combines **rule-based logic + machine learning**
* Prioritizes **high precision decisions**
* Provides **clear, human-readable explanations using SHAP**
* Generates **user-level risk scores and actionable financial tips**

The result is a system that is not just accurate — but **interpretable, auditable, and practical**.

---

## 🧠 Core Idea

Instead of relying purely on machine learning:

### ➤ Use rules where the answer is obvious

### ➤ Use ML where the problem is ambiguous

### ➤ Use SHAP to explain ML decisions

This reduces model complexity, improves precision, and increases trust.

---

## ⚙️ System Architecture

```
Raw Transactions
      ↓
Feature Engineering Pipeline
      ↓
Rule Engine (High-confidence cases ~60%)
      ↓
ML Classifier (XGBoost / LightGBM)
      ↓
SHAP Explainability Layer
      ↓
Risk Scoring Engine
      ↓
Tip Generation Engine
      ↓
FastAPI Backend
```

---

## 🧩 Key Components

### 1️⃣ Rule Engine (High-Confidence Layer)

Handles deterministic cases with near certainty:

* EMI / loan payments → Essential
* Luxury merchants → Non-essential
* Grocery threshold logic
* Utilities, rent, healthcare → Essential

📌 Output:

* Label (`essential`, `non_essential`, `unresolved`)
* Reason for decision
* Confidence score

👉 Covers ~60% of transactions without ML

---

### 2️⃣ ML Classifier (Ambiguous Cases Only)

Trained **only on unresolved transactions** to avoid learning trivial patterns.

Models used:

* XGBoost
* LightGBM

Features include:

* Transaction amount
* Credit utilization
* EMI-to-income ratio
* Rolling 30-day spend
* Monthly spend ratio
* Behavioral signals (weekend, month, etc.)
* Merchant, category, archetype

📊 Training setup:

* Stratified 80/20 split
* Threshold tuning targeting **92% precision**
* Recall optimized as secondary objective

---

### 3️⃣ SHAP Explainability

Every ML prediction is explained using SHAP:

Example output:

```
Prediction: Non-essential

Top contributing factors:
• merchant = Amazon → pushes toward non-essential  
• credit_utilization → increases risk  
• month = December → higher discretionary behavior  
```

📌 Stored per prediction:

* Top 3 features
* SHAP value
* Direction (toward essential / non-essential)

---

### 4️⃣ Risk Scoring Engine

Transforms classified transactions into a **user-level risk score (0–100)**.

Factors:

* Credit utilization
* Missed payments (last 90 days)
* EMI-to-income ratio
* Non-essential spending trend

Each factor triggers:

* Severity (`info`, `warning`, `critical`)
* Penalty

Final output:

```
Score: 67
Risk Level: Medium
Flags: [...]
```

---

### 5️⃣ Tip Generation Engine

Generates **actionable financial advice** based on user behavior.

Example:

* “Your non-essential spending increased by 30% this month”
* “Consider reducing discretionary expenses to improve risk score”

Uses:

* Rule-based logic
* Jinja templates for dynamic messaging

---

### 6️⃣ FastAPI Backend

Production-ready API with:

#### Endpoints:

* `POST /classify` → classify transactions
* `POST /upload-transactions-csv` → upload user data
* `GET /user/{id}/score` → get risk score
* `GET /user/{id}/tips` → get financial tips
* `GET /analytics/summary` → system-wide analytics
* `GET /health` → health check

Includes:

* Rate limiting
* Typed request/response schemas
* Modular service layer

---

## 📊 Synthetic Data Generation

Custom generator creates **realistic financial behavior**:

* 500,000 transactions
* ~1,000 users
* Behavioral archetypes:

  * Impulse buyer
  * Debt spiral
  * Healthy
  * Recovering
  * Balanced

Patterns modeled:

* Salary cycles
* Weekend spending
* Seasonal spikes (Nov/Dec +40%)
* Behavioral drift over time

Noise injected:

* 3% misclassification
* 1.5% duplicates
* Missing data gaps
* Behavioral shifts

---

## 🛠️ Tech Stack

**Backend**

* FastAPI
* Pandas / NumPy

**Machine Learning**

* XGBoost
* LightGBM
* Scikit-learn

**Explainability**

* SHAP

**Experiment Tracking**

* MLflow

**Data**

* Faker (synthetic data)
* PyArrow

---

## 📁 Project Structure

```
backend/
├── app/
│   ├── api/
│   ├── services/
│   ├── rule_engine.py
│   ├── combined_classifier.py
│   ├── train_classifier.py
│   ├── explainability.py
│   ├── risk_scoring.py
│   ├── tip_engine.py
│
├── data/
├── models/
├── scripts/
├── tests/
├── main.py
├── requirements.txt
```

---

## 🚀 How to Run

### 1. Setup

```bash
cd backend
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Mac/Linux

pip install -r requirements.txt
```

---

### 2. Generate Data

```bash
python scripts/generate_data.py
```

---

### 3. Feature Engineering

```bash
python scripts/engineer_features.py
```

---

### 4. Train Models

```bash
python -m app.train_classifier
```

---

### 5. Run API

```bash
uvicorn main:app --reload
```

---

## 📌 Example API Usage

### Classification

```json
POST /classify
```

Input:

```json
{
  "transactions": [
    {
      "amount": 29.99,
      "merchant": "Amazon",
      "category": "shopping"
    }
  ]
}
```

Output:

```json
{
  "label": "non_essential",
  "confidence": 0.94,
  "source": "ml_model",
  "top_contributing_features": [...]
}
```

---

## 📈 Why This Project Stands Out

Most ML projects:

* Train a model
* Show accuracy
* Stop there

This project:

* Combines **rules + ML intelligently**
* Optimizes for **precision, not just accuracy**
* Adds **explainability at prediction level**
* Extends into **risk scoring + decision systems**
* Provides **end-to-end API architecture**

👉 This is closer to a **production system**, not a notebook experiment.

---

## 🔮 Future Improvements

* Frontend dashboard (React + charts)
* Real-time streaming classification
* Model monitoring (drift detection)
* User authentication & persistence
* Replace in-memory store with database (PostgreSQL)

---

## 🤝 Feedback

Open to feedback, especially on:

* Explainability approach
* Hybrid rule + ML design
* Risk scoring methodology

---

## ⭐ If you found this interesting

Feel free to star the repo or connect!

