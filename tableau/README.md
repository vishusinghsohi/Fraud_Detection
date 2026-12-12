# Fraud Risk & Model Monitoring — Tableau

## Verified notebook snapshot

The small CSVs in [Data](Data/) reproduce saved results in [analysis_model.ipynb](../analysis_model.ipynb). Dataset statistics and model test outcomes are different populations; do not join or sum them. The original split was stratified but had no fixed random seed, so the snapshot records the saved evaluation, not a newly reproduced split.

- Dataset: 6,362,620 transactions; 8,213 labeled fraud (0.1291%).
- Held-out test: 1,908,786 transactions; 2,464 actual fraud.
- Recall 94.72%, precision 2.26%, F1 4.42%, accuracy 94.71%.
- 100,840 false positives and 2,334 true positives (43.2 false alerts per detected fraud).

## Tableau dashboard layout

Use Tableau Desktop Public Edition. Connect each CSV as a separate text data source.

| Worksheet | Rows | Columns / Marks |
|---|---|---|
| Transaction risk | Transaction Type | SUM(Fraud Rate); Bar; percentage with 2 decimals |
| Model performance | Metric | SUM(Score); Bar; percentage with 2 decimals |
| Test outcomes | Actual | Predicted; Text = SUM(Transactions) |

Create a fixed 1250 × 850 dashboard. Add a header, dataset-wide KPI cards, the three sheets, and an action brief. Keep dataset-wide KPIs separate from test metrics. Publish via Server > Tableau Public > Save to Tableau Public after reviewing the workbook in Desktop.

## Expand with the original dataset

The original CSV is not in GitHub. Download from the source linked in the root README, then run from the repository root:

```bash
pip install pandas
python tableau/prepare_tableau_data.py "AIML Dataset.csv"
```

Connect Tableau to `tableau/Data/transaction_aggregates.csv`. This aggregated dataset supports simulation-day, type and amount-band filters, with no customer/account IDs.

Calculated fields:

- Fraud rate: `SUM([Fraud_Transactions]) / SUM([Transactions])`
- Fraud amount share: `SUM([Fraud_Amount]) / SUM([Total_Amount])` (guard against zero denominator)
- Legitimate transactions: `SUM([Transactions]) - SUM([Fraud_Transactions])`

Add simulation-day trends, fraud transaction amounts by type, and amount-band analysis. PaySim is simulated data; the step is not a real calendar date and the amounts should not be assumed to be USD. Aggregate results are not financial losses or prevented losses. The export script needs the original data for full execution.

## Decision brief

Transfers have the highest observed fraud rate (0.7688%), followed by cash-outs (0.1840%). Prioritize these transaction types for investigation hypotheses, not blanket blocking. Low precision means alerts require triage and threshold evaluation on separate validation data before any deployment. The prototype uses balance changes that may only be available after transaction processing. No live monitoring or production readiness is claimed.
