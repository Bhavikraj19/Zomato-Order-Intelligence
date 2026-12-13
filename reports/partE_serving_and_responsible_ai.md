# Part E: Serving and Responsible AI

## Task 1: API Development using FastAPI

**Status:** Completed and pushed to GitHub.

Implemented a FastAPI application in `app/main.py`.

### API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Welcome message |
| `/health` | GET | API health check |
| `/info` | GET | Model information and features |
| `/predict/eta` | POST | Delivery-time prediction |
| `/predict/cancel-risk` | POST | Cancellation-risk prediction |
| `/support/ask` | POST | Customer support assistant |

### Implementation Details

- Loaded saved ETA and cancellation models during application startup.
- Loaded the saved cancellation threshold from `models/cancel_threshold.json`.
- Used Pydantic models for request validation.
- Restricted weather values to `clear`, `rain`, and `heavy_rain`.
- Reused the existing Part D support assistant and guardrails.
- Added input validation and rejected unexpected request fields.

### Testing

Created `tests/api_checks.py` to verify API functionality.

Results:

- Basic API endpoints: PASS
- Five ETA predictions matched offline model predictions: PASS
- Five cancellation predictions matched offline model predictions: PASS
- Saved cancellation threshold and flags verified: PASS
- Invalid items rejected with HTTP 422: PASS
- Invalid weather rejected with HTTP 422: PASS
- Prompt injection blocked: PASS

**Final result:** All API checks passed.

### GitHub

Commit: `5f3a60f`

Branch: `main`

---

## Task 2: Python Project Packaging

**Status:** Implementation and initial testing completed.

### Packaging Configuration

Created `pyproject.toml` in the project root directory.

Configured:

- Build backend: setuptools
- Build requirements: setuptools and wheel
- Project name: `zomato-order-intelligence`
- Version: `1.0.0`
- Python requirement: Python 3.12 or later
- Package discovery: `app`, `guardrails`, and `src`
- Project dependencies: NumPy, pandas, SciPy, scikit-learn, PyTorch, Transformers, Sentence Transformers, ChromaDB, BM25, LangChain text splitters, FastAPI, and Uvicorn.

### Packaging Tests

Executed:

`python -m pip install -e . --no-deps`

Result: Editable package installation successful.

Executed:

`python -c "import app, guardrails, src; print('All project packages imported successfully')"`

Result: All project packages imported successfully.

### Final Result

The project was successfully installed as an editable Python package with version `1.0.0`.

The packaging configuration supports installation and package discovery for the project's Python modules.

### GitHub

Task 2 commit and push are pending.
