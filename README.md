# Customer churn prediction

[**Open the live dashboard**](https://ketan-customer-churn.streamlit.app/) · Try changing Contract from Month-to-month to Two year with the sample inputs. The estimated score changes from 72.1% to 35.3%.

Streamlit Community Cloud hosts the dashboard. Run the API locally using the commands below.

A retention dashboard and prediction API for IBM's Telco sample. Enter nine service and billing details to get a churn score, a review flag and the five largest SHAP effects in the dashboard. The dashboard and API call the same Python scoring function. Scoring does not save customer records. Saving a plan comparison is optional.

## Run

On Windows, extract to a separate folder and double-click **start.cmd** with Python on PATH. This creates an isolated environment and installs dependencies. Visit http://localhost:8501 and http://127.0.0.1:8000/docs. Close both terminals to stop. Python 3.12 was used for verification. If using an existing environment with the packages installed, skip setup and run the last two commands in separate terminals.

    python -m pip install -r requirements.txt
    python -m pytest -q
    python -m uvicorn api.main:app
    python -m streamlit run app.py

Alternatively run **docker compose up --build**. The included model works offline after installation. For a CMD request from the project directory use

    curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@example.json"

GET /health checks model availability. POST /predict validates the nine inputs, rejects extra keys and returns probability, threshold, review and log-odds contributions. Input limits reflect the sample domain. The contributions sum with the intercept before the logistic transformation. They are associations, not causal effects.

## Experiment

[IBM Telco Customer Churn CSV](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) • 7,043 unique customer IDs • 1,869 churn events (26.54%).

Run **python -m src.train** to download the CSV with a checksum check, or supply the original file at data/raw/customer_churn.csv. The optional notebook in notebooks/ runs in a Jupyter kernel with these dependencies. The 11 blank accumulated charges at zero tenure are assumed zero. Other unexpected missing predictors stop training. Customer IDs and demographics are excluded. Stratified random splits with seed 42 reserve 4,507 records for fitting, 1,127 for validation and 1,409 for testing. Standardization and one-hot encoding are fitted only on training rows.

Logistic regression gave validation ROC-AUC 0.849 vs 0.842 for a 200-tree random forest. Logistic regression supports compact JSON export and feature contributions. A validation sweep from 0.10 through 0.90 in 0.01 steps selected 0.42 for F1. The training script verifies score parity on every held-out row before updating models/model.json and reports/results.json. Restart services after retraining.

| Held-out metric | Logistic regression | Always predict stay |
|---|---:|---:|
| ROC-AUC | 0.839 | 0.500 |
| Average precision | 0.641 | 0.265 |
| Accuracy | 78.3% | 73.5% |
| Precision | 58.3% | 0 by convention |
| Recall | 64.2% | 0% |
| F1 | 0.611 | 0 |

Of 412 customers flagged, 240 churned and 172 stayed. The model missed 134 churners. A real team would select a threshold against outreach costs and retention capacity.

## Limits

This sample records historical churn. The split does not validate future performance. Check feature availability at prediction time, probability calibration, drift and subgroup performance before operational use. The demo has no authentication. Keep the API local and use sample records in the dashboard.

## Churn trends and batch review

Compare observed churn rates by contract, service, payment, tenure or monthly charges. Run `python -m src.segments` to rebuild the offline aggregate from the IBM sample. Each group covers the same 7,043 customers. Avoid adding totals across groups.

Open **Batch review** to compare three sample contracts, download the CSV template, or upload up to 10,000 example rows (5 MB, UTF-8). Keep all nine headers and omit identifiers and targets. Use whole months for tenure. Results retain original record numbers starting at 1. Set outreach capacity and export the highest scoring records. The CSV stores probabilities as fractions. The review threshold stays at 0.42. Billed charges do not measure avoided loss.

For programmatic use, POST a JSON array of 1 to 10,000 objects shaped like `example.json` to `/predict/batch`. The response preserves input order. Invalid records reject the batch. Try it locally in /docs with sample data.

## Explain a review

Customer review shows the five largest signed effects and expands to all nine. POST the same JSON as /predict to /explain to get the original prediction plus base_log_odds, shap_log_odds and actions. The downloaded JSON includes the same fields.

For this additive logistic model, the exact interventional SHAP value of each field in log-odds is its fitted contribution minus its mean contribution across training rows. Numeric terms are already centered. Training frequencies center each categorical field as one group. Add the nine values to the training mean log-odds and apply the logistic function to recover the probability. These values describe associations, including among correlated fields. They do not estimate the impact of changing a plan.

Flagged accounts get up to three rule-based conversation suggestions. Review these with a human. The optional draft button sends only the first predefined suggestion to Qwen 3 (qwen3:4b) at the Streamlit server's local Ollama endpoint, 127.0.0.1:11434. It requires Ollama and the model on that host. If unavailable the suggestions still work. Nothing is sent to customers.

To reproduce the comparison, run `python -m src.benchmark`. With XGBoost and CatBoost installed, add `--extended`. The benchmark writes reports/benchmark.json without replacing model weights.

## What-if simulator

Choose the starting account in Customer review. Open What-if simulator, select a proposed contract and adjust the monthly bill. Only those two fields change. The score difference is in percentage points and does not measure the causal impact of an offer.

POST /simulate accepts a JSON object containing customer (the full example.json object), contract (a valid contract label) and monthly_charges (the proposed total monthly bill from 0 to 120). The endpoint returns both probabilities, review flags, the threshold and changes in probability and monthly bill. It never writes history.

### Optional comparison history

Save comparison stores the selected plan terms, monthly bills, scores, threshold and UTC time. The default keeps up to 50 entries in the current Streamlit session. Export comparisons downloads the visible history as CSV.

For a private local demo with PostgreSQL, set CHURN_DB_PASSWORD in the shell environment to a new local password and run:

    docker compose -f compose.yaml -f compose.history.yaml up --build

The database uses a persistent Docker volume without a published database port. Alternatively, install requirements.txt and set CHURN_HISTORY_DSN to a dedicated PostgreSQL database connection string for the dashboard process. The account needs permission to create the churn_comparisons table and read and insert records. Keep credentials out of source control.

The dashboard reads the latest 50 summaries only when saving or pressing Load recent comparisons. Older rows remain in PostgreSQL. All visitors to that instance share history. Keep this mode local with sample data until authentication and access controls are in place.

## Campaign ROI and monitoring

Open **Batch & ROI** and select the review capacity. The ROI panel uses just the shortlist. It estimates saved accounts as the sum of scores times the assumed prevention rate. Each monthly bill is weighted by its churn score, extra months retained, prevention rate and contribution margin. Subtract the cost of contacting every shortlisted account to get net contribution. ROI divides this result by campaign cost and is unavailable when cost is zero. These are illustrative assumptions, with no measured intervention effect.

Drift monitoring uses the full validated upload. The reference contains aggregate distributions of nine inputs and model scores from the 4,507 training rows. Retraining regenerates reports/reference.json. For each field, total variation distance is half the sum of absolute differences between bin shares. Numeric cut points are in src/impact.py. The default 15% threshold and minimum of 100 rows are screening heuristics. This is an on-demand check. Evaluating actual performance over time requires later churn outcomes.

## Retention assistant

On the V2 branch, open **AI assistant**. The first four tasks use the current Customer review inputs. Risk explanation translates the largest SHAP effects, Retention strategy orders next steps, and Email draft and Call script produce customer-facing text. Review drafts before use. No messages are sent.

Executive summary and Ask the batch use all validated accounts in Batch & ROI, including the three demonstration plans when no CSV is uploaded. Ask about average risk, flagged accounts, contract groups, the highest score or who to contact first. For example, try “Who should I prioritize with a budget of 50000?” Set cost per account in the same currency. The calculation ranks flagged accounts by risk, assumes a flat contact cost and shows the first ten record numbers. It does not optimize incremental profit. Unsupported questions receive a help message. The last eight exchanges stay in the current session and reset when the batch or budget controls change.

Offline mode is the default. It needs no network and gives repeatable calculations and templates. Local Qwen uses qwen3:4b through Ollama on the machine running Streamlit. With Ollama running and the model present, choose Local Qwen then Generate. The dashboard allows a three-minute read timeout and keeps the offline source if generation fails. A hosted Streamlit app cannot reach a laptop's loopback address.

To optionally enable cloud writing in a private environment, set RETENTION_CHAT_URL to a trusted HTTPS chat completions endpoint, RETENTION_CHAT_MODEL to its model ID and RETENTION_CHAT_KEY to a server-side secret. The endpoint must accept OpenAI-compatible chat messages. Never commit a key. Only the explicit cloud button sends the displayed evidence and writing instructions. Evidence can include individual account attributes, scores or record numbers. Use synthetic data only. Raw uploads and free-text questions are excluded. Keep this off on public demos to avoid uncontrolled usage. No automatic provider fallback occurs.
