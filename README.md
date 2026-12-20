# Zomato Order Intelligence Platform

An end-to-end food delivery intelligence platform built using synthetic Zomato-style data. The project combines machine learning, customer intelligence, a retrieval-based support assistant, API serving, monitoring, data drift detection, and responsible AI practices.

## Key Features

- **Delivery-time prediction:** Predicts delivery duration using an ElasticNet regression pipeline.
- **Cancellation-risk prediction:** Estimates cancellation probability using Logistic Regression and a validated decision threshold.
- **Customer intelligence:** Customer segmentation, anomaly detection, and collaborative filtering.
- **Support assistant:** Ticket triage and retrieval-based question answering with input/output guardrails.
- **API serving:** FastAPI endpoints for predictions and support queries.
- **MLOps:** Automated release gates, structured logging, monitoring, and data drift detection.
- **Responsible AI:** Fairness evaluation, privacy auditing, model cards, risk documentation, and human oversight.

## Project Structure

```text
Zomato-Order-Intelligence/
|
|-- app/                 # FastAPI application, prediction and support modules
|-- data/                # Synthetic datasets and help-center documents
|-- docs/                # Model cards, decisions, risk register and verification
|-- experiments/         # Model experiments and comparison results
|-- guardrails/          # Input, output and content-policy guardrails
|-- mlops/               # Release gates, monitoring, drift and responsible AI
|-- models/              # Saved model pipelines and threshold configurations
|-- prompts/             # Support assistant prompts
|-- reports/             # Evaluation and audit reports
|-- scripts/             # Part A-D data science and evaluation scripts
|-- src/                 # Data cleaning, feature engineering and modelling
|-- tests/               # Automated test suite
|
|-- pyproject.toml       # Python package configuration
|-- requirements.txt     # Project dependencies
|-- README.md
```

## Dataset

All datasets are synthetic and generated for academic purposes.

**Important files include:**

| File | Description |
|---|---|
| `data/orders.csv` | Raw order dataset |
| `data/restaurants.csv` | Restaurant information |
| `data/customers.csv` | Customer information |
| `data/tickets.csv` | Customer support tickets |
| `data/interactions.csv` | Customer-restaurant ratings |
| `data/help_center.json` | Help-center knowledge documents |
| `data/golden_set.json` | Retrieval evaluation questions |
| `data/oos_questions.json` | Out-of-scope support questions |
| `data/anomaly_truth.csv` | Ground-truth anomaly identifiers |
| `data/train.csv` | Training dataset |
| `data/test.csv` | Test dataset |

### Main Order Features

| Column | Description |
|---|---|
| `order_id` | Unique order identifier |
| `customer_id` | Customer identifier |
| `restaurant_id` | Restaurant identifier |
| `city` | Order city |
| `order_ts` | Order timestamp |
| `distance_km` | Delivery distance |
| `prep_time_min` | Food preparation time |
| `rider_load` | Rider workload |
| `weather` | Weather conditions |
| `items` | Number of items |
| `order_value_inr` | Order value in INR |
| `payment_mode` | Payment method |
| `promo_used` | Promotion indicator |
| `delivery_time_min` | Actual delivery duration |
| `cancelled` | Cancellation indicator |
| `refund_issued` | Refund indicator |

## Installation

### Requirements

- Python 3.12 or later
- Git
- PowerShell or a compatible terminal

### 1. Clone the Repository

```powershell
git clone https://github.com/Bhavikraj19/Zomato-Order-Intelligence.git
cd Zomato-Order-Intelligence
```

### 2. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install the Project Package

```powershell
python -m pip install -e . --no-deps
```

The editable installation makes the project packages importable without copying the source files.

## Running the FastAPI Application

Make sure the virtual environment is activated.

```powershell
python -m uvicorn app.main:app --reload
```

**The application runs at:**

- **API:** http://127.0.0.1:8000
- **Interactive Swagger documentation:** http://127.0.0.1:8000/docs

Stop the development server with `CTRL + C`.

### Available API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | Application health |
| GET | `/info` | Model information |
| GET | `/metrics` | Monitoring metrics |
| POST | `/predict/eta` | Delivery-time prediction |
| POST | `/predict/cancel-risk` | Cancellation-risk prediction |
| POST | `/support/ask` | Support assistant |

The application loads the saved ETA and cancellation pipelines and cancellation threshold during startup.

## Reproduction and Verification

Run commands from the repository root with the virtual environment activated.

### Optional: Regenerate Synthetic Data

```powershell
python data/generate_data.py
```

This regenerates synthetic datasets using seed `2026` and writes files into `data/`.

**Important:** This command may overwrite existing datasets. Skip it when you want to preserve the committed data. It is not required for the verification steps below.

### 1. Run the Automated Release Gates

```powershell
python -m mlops.pipeline_gates
```

Checks dataset structure, missing values, target labels, model artifacts, pipeline structure, prediction validity, and cancellation threshold configuration.

**Verified Result:** 16 checks passed, 0 failed.

### 2. Run API Verification

```powershell
$env:PYTHONPATH="."
python tests/api_checks.py
```

Checks API endpoints, model prediction consistency, request validation, threshold handling, monitoring, and prompt-injection protection.

**Verified Result:** All API checks passed.

### 3. Run Data Drift Detection

```powershell
python -m mlops.drift
```

Evaluates baseline feature distributions and a simulated drift scenario.

**Generates:**

- `reports/drift_baseline.json`
- `reports/drift_simulated.json`

**Verified Result:** Baseline showed no detected drift. Simulated distance and weather drift were detected.

### 4. Run Fairness Evaluation

```powershell
python -m mlops.fairness
```

Evaluates cancellation model performance across city groups using the existing decision threshold.

### 5. Run Privacy Audit

```powershell
python -m mlops.privacy_audit
```

Classifies dataset fields into privacy-related categories without printing customer record values.

### 6. Run Human Oversight Evaluation

```powershell
python -m mlops.human_oversight
```

Evaluates low-, medium-, and high-risk cancellation bands and their associated human review actions.

### 7. Run the Complete Automated Test Suite

```powershell
python -m pytest tests -v
```

**Verified Result:** 25 tests passed.

## Model Performance

### Delivery-Time Prediction

**Selected Model:** ElasticNet Regression.

| Metric | Result |
|---|---:|
| RMSE | 4.9173 minutes |
| MAE | 3.5314 minutes |
| R² | 0.88884 |

### Cancellation-Risk Prediction

**Selected Model:** Logistic Regression.

| Metric | Result |
|---|---:|
| Accuracy | 0.8645 |
| Precision | 0.2477 |
| Recall | 0.5223 |
| F1-score | 0.3361 |
| PR-AUC | 0.3152 |
| ROC-AUC | 0.8046 |
| Decision threshold | 0.12 |

The threshold was selected using out-of-fold training predictions.

### Customer Intelligence

- Customer segmentation using K-Means.
- Anomaly detection using Isolation Forest.
- Collaborative filtering for customer-restaurant recommendations.

### Support Assistant

- Ticket triage using Qwen2.5-0.5B.
- Retrieval using the `all-MiniLM-L6-v2` sentence-embedding model and Chroma.
- BM25, dense retrieval, reciprocal rank fusion, and cross-encoder evaluation.
- Input and output safety guardrails.

## MLOps and Responsible AI

**The project includes:**

- Automated model and data release gates.
- Structured application logging.
- API monitoring metrics.
- Baseline and simulated data drift detection.
- City-level fairness evaluation.
- Dataset privacy classification.
- Human oversight policies for cancellation-risk predictions.
- Model cards and documented model decisions.

**Documentation in the `docs/` directory:**

- `docs/model_cards.md`
- `docs/model_decisions.md`
- `docs/risk_register.md`
- `docs/human_oversight.md`
- `docs/verification_log.md`

## Free and Local Execution

This project is designed to run locally without paid cloud infrastructure.

- **Model inference:** Uses locally saved model artifacts in `models/`.
- **ETA and cancellation models:** Scikit-learn pipelines loaded from local Joblib files.
- **Support embeddings:** Uses `sentence-transformers` with `all-MiniLM-L6-v2`.
- **Vector database:** Chroma runs locally.
- **API:** FastAPI and Uvicorn run locally.
- **Docker:** Not required for the documented development workflow.

The support assistant's model and embedding components may require an initial model download and sufficient memory. Once the required components are available locally, inference can run without a paid hosted API.

## Version Control and Experiment Management

The project uses Git with `main` as the primary integration branch.

- The repository contains more than 12 meaningful commits across more than 8 calendar days.
- Completed project tasks are committed and pushed to GitHub.
- Experimental model comparisons and evaluation outputs are retained in `experiments/`.
- Final selected model artifacts are stored in `models/`.
- Future experiments should be developed on separate feature or experiment branches and merged into `main` only after review and successful testing.
- Temporary files, virtual environments, and local caches are excluded from version control where appropriate.

**Repository:** https://github.com/Bhavikraj19/Zomato-Order-Intelligence

## Limitations

- All project datasets are synthetic and do not represent actual Zomato customer transactions.
- Model performance on synthetic data does not guarantee performance on real-world delivery operations.
- Cancellation-risk predictions should support, not replace, human decisions.
- Fairness and privacy audits are limited by the available synthetic data and selected evaluation methods.
- The support assistant is not a substitute for official customer support or policy decisions.

## Academic Disclaimer

This project was developed for educational and capstone purposes as an end-to-end machine learning and MLOps demonstration.