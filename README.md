# SegmentIQ AI — Predictive CLV & Prescriptive Marketing Intelligence Engine

An AI-integrated customer analytics platform that predicts each customer's future value,
their likelihood to buy again, and prescribes the single best next action to grow that
value — built on 75,000 real transactions across 10,000 customers.

**Live demo:** _add your Streamlit Cloud link here_
**Dataset:** Retail transactions (Jan 2024 – Dec 2025) across 5 product categories, 4 purchase
channels, 8 regions, and 5 acquisition channels.

## What it does

| Layer | Technique | Output |
|---|---|---|
| Behavioral foundation | RFM (Recency, Frequency, Monetary) | Per-customer behavioral profile |
| Segmentation | K-Means clustering | 5 segments: Champions, Loyal, Potential Loyalists, At Risk, Hibernating (+ Never Purchased) |
| Customer Lifetime Value | BG/NBD + Gamma-Gamma (`lifetimes`) | Probabilistic 12-month CLV per customer |
| Propensity to buy | XGBoost, calibration/holdout validated | Probability of purchase in next 90 days (AUC ≈ 0.75) |
| Next-best-offer | Rule engine combining CLV + propensity + segment | One specific recommended offer + priority per customer |
| Attribution | Revenue analysis + linear regression | Which acquisition/purchase channels actually drive revenue |
| Personalization | LLM-generated copy (Claude API, with template fallback) | Segment-specific subject lines and offer copy |
| Simulation | What-if ROI model | Broadcast vs. AI-targeted campaign profit comparison |

## Project structure

```
├── main.py                                  # Streamlit dashboard (reads precomputed CSVs)
├── pipeline.py                             # Offline ML pipeline (run once to regenerate outputs)
├── requirements.txt                        # Lightweight deployment deps (dashboard only)
├── customer_master.csv                     # Per-customer scored output (segment, CLV, propensity, offer)
├── kpis.csv, monthly_sales.csv, ...         # Precomputed aggregates for the dashboard
```

The heavy ML dependencies (`scikit-learn`, `xgboost`, `lifetimes`) are only needed to
**re-run `pipeline.py`** against new data. The deployed Streamlit app itself only needs
`streamlit`, `pandas`, `plotly`, and `requests` — keeping it fast and cheap to host.

## Running locally

```bash
pip install -r requirements.txt
streamlit run main.py
```

To regenerate the model outputs from a new dataset:

```bash
pip install scikit-learn xgboost lifetimes openpyxl
python pipeline.py
```

## Connecting live AI-generated campaign copy

The "AI Personalized Campaigns" page works out of the box using a rule-based template
engine. To generate copy live with Claude, paste an Anthropic API key into the sidebar
field on that page (kept in-session only, never stored).

## Methodology notes

- **CLV**: BG/NBD models whether a customer is still "alive" (active) and their expected
  purchase frequency; Gamma-Gamma models expected spend per transaction independently of
  frequency. Multiplying the two gives a 12-month CLV that naturally discounts customers
  who've gone quiet — more rigorous than an average-order-value × frequency estimate.
- **Propensity model**: trained on a genuine calibration/holdout split (features from
  data ≤90 days before a cutoff, label = did they purchase in the 90 days after) — not
  fit and evaluated on the same period, so the AUC reflects real forward-looking accuracy.
- **Attribution**: acquisition-channel effect is estimated via linear regression
  controlling for customer tenure and region, to separate a channel's association with
  revenue from customers who simply joined earlier or live in a higher-spending region.
- **ROI simulator**: uses `Expected_Response_Value = Propensity_Score × Predicted_CLV_12M`
  as the expected-value basis for comparing broadcast vs. targeted campaigns. Treat the
  output as directional — validate against a real holdout control group before scaling spend.

## Author

Built as part of an advanced AI-integrated data analyst portfolio project
(Marketing / Customer Analyst track).
