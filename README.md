# Payment Anomaly Detection: Unsupervised Risk Scoring for Cross-Border Transactions

MSc Business Analytics project (Queen Mary University of London) on spotting unusual payments in a large cross-border payments dataset without fraud labels. The notebook goes from raw data to features, then to several anomaly detection models, and ends with a review queue that a compliance team could use.

## What the notebook does

1. **Data cleaning and checks:** handles missing values (including keeping Namibia's ISO code `NA`), duplicates, mixed currencies (converted to EUR) and skewed amounts (log transform).
2. **Exploratory analysis:** amount categories (penny tests, standard, large), payer types, virtual accounts, payment direction, flows between countries and regions, timing patterns and gaps in the data.
3. **Feature engineering based on known risk patterns:**
   - `AMOUNT_ZSCORE_PAYER`: a robust (median/MAD) z-score of each amount against that payer's own history
   - `COUNTRY_RISK_SCORE`
   - `FLAG_NEW_PAIR`: first payment between a payer and a payee
   - `FLAG_FANIN_AND_UNUSUAL_AMOUNT`: many payers paying one payee, combined with an unusual amount
   - `FLAG_DIRECTION_REVERSAL_STRONG`: an account with only incoming payments suddenly sends money out
   - EU CESOP exposure tagging (Directive 2020/284), which requires reporting payees with more than 25 cross-border payments in a quarter
4. **Feature selection:** a filter-method framework and a correlation check on the final features.
5. **Models (unsupervised):**
   - Isolation Forest
   - PCA reconstruction error, as a simple linear baseline
   - Deep autoencoder (PyTorch, fixed seeds so results can be reproduced)
   - A combined ensemble of the Isolation Forest and the autoencoder, sorting payments into **pass / review / block** groups
6. **Ready for production use:** concept-drift monitoring with the Population Stability Index (PSI), a summary scorecard and an export for a Power BI compliance dashboard.

## Tech

Python · pandas · NumPy · scikit-learn · PyTorch · SHAP · statsmodels · SciPy · matplotlib · seaborn · Plotly · NetworkX

## Running it

```bash
pip install -r requirements.txt
jupyter notebook payment_anomaly_detection.ipynb
```

The dataset is **not included** because it is confidential. To run the notebook, place a CSV with the same columns at `data/raw_data.csv`. The main columns are `TRANSACTION_DATE`, `AMOUNT`, `CURRENCY`, `TRANSACTION_TYPE`, payer and payee name, country and entity type, and `IS_VIRTUAL_ACCOUNT?`.
