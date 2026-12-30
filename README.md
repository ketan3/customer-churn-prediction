# Customer churn prediction · Retention desk

[**Try the dashboard**](https://ketan-customer-churn.streamlit.app/) · [Sample account](example.json) · [Evaluation results](reports/results.json) · [Automated checks](https://github.com/ketan3/customer-churn-prediction/actions/workflows/checks.yml)

A retention team has time to contact only a fraction of its customers. Who should it call first, what should it ask about, and how much could it afford to spend?

Retention desk ranks telecom accounts by estimated churn risk, explains each score and lets analysts explore outreach costs. The logistic regression model flagged **412 of 1,409 held-out accounts**. Of those flagged, **240 actually churned**. Contacting every flagged account would also have reached 172 customers who stayed and missed 134 who left.

![Customer review showing estimated churn risk and the five strongest factors](docs/images/review.png)

**Stack** · Python 3.12 · pandas · scikit-learn · Streamlit · FastAPI · Pydantic · PostgreSQL · Docker · GitHub Actions

## Try the demo

Use sample data only. The public Streamlit dashboard runs without an API key. The standalone FastAPI service runs locally.

1. **Customer review** starts with a five-month account on a month-to-month contract. Its estimated churn risk is **72.1%**. Expand the calculation to inspect all nine factors.
2. **What-if simulator** changes the contract to two years. With the same bill and services, the score falls to **35.3%**. This compares two predictions. It cannot establish that offering the contract would prevent churn.
3. **Batch & ROI** starts with three example plans. Two cross the 42% review threshold. Filter the list, set contact capacity and export the shortlist. Try changing the cost per contact and assumed retention rate to see when outreach breaks even.
4. **Retention tools** answers a limited set of questions using calculations and templates. Choose **Ask the batch** and enter “Who should I contact first?” to rank flagged accounts within a budget. Email and call drafts stay in the dashboard until downloaded.

![Comparison of current and proposed plan scores](docs/images/scenario.png)

## Where churn was concentrated

In the [IBM Telco sample](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), 1,869 of 7,043 accounts churned (26.5%). In **Churn trends**, compare groups by contract, internet service, payment method, tenure or monthly charges.

| Group | Churned | Accounts | Observed churn |
|---|---:|---:|---:|
| First six months | 784 | 1,481 | 52.9% |
| Months 49–72 | 213 | 2,239 | 9.5% |
| Month-to-month contract | 1,655 | 3,875 | 42.7% |
| Two-year contract | 48 | 1,695 | 2.8% |

The early-tenure gap makes onboarding a useful place to investigate. A randomized outreach pilot could measure whether a check-in reduces churn enough to cover its cost. Tenure and contract groups overlap, so their counts cannot be added.

![Historical churn rates and account counts by contract](docs/images/trends.png)

## Model selection

The [benchmark](reports/benchmark.json) compares 13 configurations using the same five stratified folds on 4,507 training rows. Challengers add log-transformed tenure. Only the original model and the highest-ranked challenger in this run were scored on the separate 1,127-row validation split.

| Model | Mean CV ROC-AUC | Validation ROC-AUC | Validation average precision |
|---|---:|---:|---:|
| Logistic regression, original | 0.8407 | **0.8492** | **0.6704** |
| Logistic regression, log tenure, C=1 | 0.8446 | — | — |
| Random forest, minimum leaf size 12 | 0.8441 | — | — |
| Histogram gradient boosting, 4 leaves, 120 rounds | **0.8451** | 0.8487 | 0.6643 |

The small cross-validation advantage of boosting did not carry over to validation. Logistic regression stayed in the app because its weights are easy to inspect, export and explain. A sweep from 0.10 to 0.90 in steps of 0.01 selected **0.42** by validation F1.

| Held-out results | ROC-AUC | Average precision | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.839 | 0.641 | 78.3% | 58.3% | 64.2% | 0.611 |
| Always predict stay | 0.500 | 0.265 | 73.5% | — | 0% | 0 |

The [training pipeline](src/train.py) uses stratified random splits with seed 42. It treats 11 blank total charges at zero tenure as zero, excludes IDs and demographic fields, and fits scaling and one-hot encoding on training rows only. It verifies that the exported scorer reproduces every held-out probability.

**How explanations work.** For this additive model, subtracting each field's average training contribution from its contribution for one customer gives its interventional SHAP value in log-odds. Adding all nine effects to the training mean log-odds and applying the logistic function reproduces the score. Correlated attributes can share information.

## Architecture

```mermaid
flowchart TD
    A["IBM Telco CSV"] --> B["pandas and scikit-learn training"]
    B --> C["Model weights and training frequencies"]
    B --> D["Evaluation and drift reference"]
    C --> E["Shared Python scorer"]
    F["Account form or CSV"] --> G["Streamlit dashboard"]
    H["JSON requests"] --> I["FastAPI"]
    G --> J["Pydantic validation"]
    I --> J
    J --> E
    E --> K["Predictions and explanations"]
    K --> G
    K --> I
    D --> G
    G -->|"Explicit save"| L["Session or optional PostgreSQL"]
```

Streamlit imports the scoring functions directly. It does not require a separate API server. Scoring does not persist uploaded accounts. Only an explicit comparison save writes a summary.

## Run locally

With Docker Compose, run `docker compose up --build` from the repository root. On Windows with Python installed, [start.cmd](start.cmd) sets up an environment and launches both services.

For a manual installation, use Python 3.12 and a virtual environment.

```bash
git clone https://github.com/ketan3/customer-churn-prediction.git
cd customer-churn-prediction
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [the dashboard](http://localhost:8501). For [interactive API documentation](http://127.0.0.1:8000/docs), run `python -m uvicorn api.main:app` in a second terminal using the same environment.

## API

| Method | Path | Input and output |
|---|---|---|
| GET | `/health` | Checks that the model can load |
| POST | `/predict` | One [sample-shaped object](example.json) → probability, threshold, review flag and raw contributions |
| POST | `/predict/batch` | Array of 1–10,000 accounts → numbered predictions in input order |
| POST | `/explain` | One account → prediction plus baseline, nine centered SHAP effects and suggested actions |
| POST | `/simulate` | `customer` object, `contract` and `monthly_charges` → before and after scores, flags and percentage-point change |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@example.json"
```

The API rejects unknown fields and inconsistent service choices. An invalid row rejects the batch. For CSV uploads use the template in **Batch & ROI** (UTF-8, 5 MB maximum, 10,000 rows). Keep exactly the nine headers and omit IDs and labels. The dashboard ranks by score while retaining the original record numbers. Downloaded probabilities are fractions.

## Reproduce the analysis

```bash
python -m pytest -q
python -m src.train
python -m src.benchmark
python -m src.segments
```

The first run that needs raw data downloads the CSV and checks its SHA-256 digest. Alternatively, place the original file at `data/raw/customer_churn.csv`. The included model and summaries support offline scoring after installation. Training replaces the model, results and drift reference. Restart both services after retraining. The optional `--extended` benchmark requires XGBoost and CatBoost.

[GitHub Actions](.github/workflows/checks.yml) runs the tests against a disposable PostgreSQL service, exercises the dashboard in Chrome, validates Docker Compose and checks that the container can load the model.

## Operating assumptions

- **Outreach economics.** Expected contribution equals the sum of score-weighted monthly bills multiplied by the assumed prevention rate, retained months and margin, less contact costs. Return on spend divides that result by total campaign cost. Zero spend makes the ratio undefined. These are planning scenarios.
- **Drift.** The dashboard compares the entire upload to the training reference for nine inputs and the score. Total variation distance is half the sum of absolute differences in bin shares. The default 15% alert threshold and minimum 100 accounts are heuristics. Measuring accuracy changes requires observed outcomes.
- **Privacy.** The demo has no authentication. Use synthetic records, keep the API local and avoid shared database history on public instances.
- **Generalization.** A historical random split cannot establish future performance. Before operational use, validate against a later period, check calibration and subgroup performance, and tune the threshold to outreach capacity and cost.

## Optional comparison history

Save comparison stores the selected plan terms, monthly bills, scores, threshold and UTC time. The default keeps up to 50 entries in the current Streamlit session. Export comparisons downloads the visible history as CSV.

For a private local demo with PostgreSQL, set CHURN_DB_PASSWORD in the shell environment to a new local password and run:

    docker compose -f compose.yaml -f compose.history.yaml up --build

The database uses a persistent Docker volume without a published database port. Alternatively, install requirements.txt and set CHURN_HISTORY_DSN to a dedicated PostgreSQL database connection string for the dashboard process. The account needs permission to create the churn_comparisons table and read and insert records. Keep credentials out of source control.

The dashboard reads the latest 50 summaries only when saving or pressing Load recent comparisons. Older rows remain in PostgreSQL. All visitors to that instance share history. Keep this mode local with sample data until authentication and access controls are in place.
