"""
SegmentIQ AI — Data Pipeline
Builds: RFM, BG/NBD + Gamma-Gamma CLV, KMeans segmentation, propensity-to-buy model,
next-best-offer engine, and channel attribution. Outputs are cached as CSVs for the
Streamlit dashboard to consume (keeps the app fast and deployment-friendly).
"""
import pandas as pd
import numpy as np
from datetime import timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

OUT = "data"

# ---------------------------------------------------------------------------
# 1. LOAD & MERGE
# ---------------------------------------------------------------------------
print("Loading data...")
txn = pd.read_excel("data/SegmentIQ_AI_Dataset.xlsx", sheet_name="Transactions")
prof = pd.read_excel("data/SegmentIQ_AI_Dataset.xlsx", sheet_name="Customer_Profile")

txn["Order_Date"] = pd.to_datetime(txn["Order_Date"])
SNAPSHOT_DATE = txn["Order_Date"].max() + timedelta(days=1)  # "today" for RFM

df = txn.merge(prof, on="Customer_ID", how="left")

# ---------------------------------------------------------------------------
# 2. RFM (per customer, as of snapshot date)
# ---------------------------------------------------------------------------
print("Computing RFM...")
rfm = df.groupby("Customer_ID").agg(
    Recency=("Order_Date", lambda x: (SNAPSHOT_DATE - x.max()).days),
    Frequency=("Order_ID", "nunique"),
    Monetary=("Sales", "sum"),
    First_Purchase=("Order_Date", "min"),
    Last_Purchase=("Order_Date", "max"),
    Avg_Order_Value=("Sales", "mean"),
    Total_Discount=("Discount", "sum"),
    Total_Quantity=("Quantity", "sum"),
).reset_index()
rfm["Tenure_Days"] = (SNAPSHOT_DATE - rfm["First_Purchase"]).dt.days

# Preferred category & channel per customer
top_cat = (df.groupby(["Customer_ID", "Product_Category"]).Sales.sum()
             .reset_index().sort_values("Sales", ascending=False)
             .drop_duplicates("Customer_ID")[["Customer_ID", "Product_Category"]]
             .rename(columns={"Product_Category": "Preferred_Category"}))
top_channel = (df.groupby(["Customer_ID", "Channel"]).Order_ID.nunique()
                 .reset_index().sort_values("Order_ID", ascending=False)
                 .drop_duplicates("Customer_ID")[["Customer_ID", "Channel"]]
                 .rename(columns={"Channel": "Preferred_Channel"}))
top_region = (df.groupby(["Customer_ID", "Region"]).Order_ID.nunique()
                .reset_index().sort_values("Order_ID", ascending=False)
                .drop_duplicates("Customer_ID")[["Customer_ID", "Region"]]
                .rename(columns={"Region": "Region"}))

rfm = rfm.merge(top_cat, on="Customer_ID", how="left")
rfm = rfm.merge(top_channel, on="Customer_ID", how="left")
rfm = rfm.merge(top_region, on="Customer_ID", how="left")
rfm = rfm.merge(prof, on="Customer_ID", how="left")

# ---------------------------------------------------------------------------
# 3. CLV — BG/NBD + Gamma-Gamma (lifetimes library)
# ---------------------------------------------------------------------------
print("Fitting BG/NBD + Gamma-Gamma CLV models...")
summary = summary_data_from_transaction_data(
    df, "Customer_ID", "Order_Date", monetary_value_col="Sales",
    observation_period_end=SNAPSHOT_DATE, freq="D"
)
summary = summary[summary["frequency"] >= 0]

bgf = None
for pen in [0.01, 0.1, 0.5, 1.0, 2.0]:
    try:
        candidate = BetaGeoFitter(penalizer_coef=pen)
        candidate.fit(summary["frequency"], summary["recency"], summary["T"])
        bgf = candidate
        print(f"BG/NBD converged with penalizer_coef={pen}")
        break
    except Exception as e:
        print(f"penalizer_coef={pen} failed to converge, trying higher...")
if bgf is None:
    raise RuntimeError("BG/NBD failed to converge at all tested penalizer values")

# Expected purchases in the next 365 days
summary["Predicted_Purchases_12M"] = bgf.conditional_expected_number_of_purchases_up_to_time(
    365, summary["frequency"], summary["recency"], summary["T"]
)
summary["Prob_Alive"] = bgf.conditional_probability_alive(
    summary["frequency"], summary["recency"], summary["T"]
)

# Gamma-Gamma needs repeat customers (frequency > 0) with positive monetary value
repeat = summary[(summary["frequency"] > 0) & (summary["monetary_value"] > 0)]
ggf = None
for pen in [0.01, 0.1, 0.5, 1.0, 2.0]:
    try:
        candidate_gg = GammaGammaFitter(penalizer_coef=pen)
        candidate_gg.fit(repeat["frequency"], repeat["monetary_value"])
        ggf = candidate_gg
        print(f"Gamma-Gamma converged with penalizer_coef={pen}")
        break
    except Exception as e:
        print(f"Gamma-Gamma penalizer_coef={pen} failed, trying higher...")
if ggf is None:
    raise RuntimeError("Gamma-Gamma failed to converge at all tested penalizer values")

summary["Predicted_CLV_12M"] = 0.0
clv_idx = repeat.index
summary.loc[clv_idx, "Predicted_CLV_12M"] = ggf.customer_lifetime_value(
    bgf, repeat["frequency"], repeat["recency"], repeat["T"], repeat["monetary_value"],
    time=12, freq="D", discount_rate=0.01
)
# For one-time buyers (frequency==0), fall back to expected purchases * their single order value
one_time = summary[summary["frequency"] == 0].index
summary.loc[one_time, "Predicted_CLV_12M"] = (
    summary.loc[one_time, "Predicted_Purchases_12M"] * summary.loc[one_time, "monetary_value"].replace(0, np.nan)
).fillna(0)

summary = summary.reset_index().rename(columns={"index": "Customer_ID"})
rfm = rfm.merge(
    summary[["Customer_ID", "Predicted_Purchases_12M", "Prob_Alive", "Predicted_CLV_12M"]],
    on="Customer_ID", how="left"
)
rfm["Predicted_CLV_12M"] = rfm["Predicted_CLV_12M"].fillna(0).clip(lower=0)
rfm["Prob_Alive"] = rfm["Prob_Alive"].fillna(0)
rfm["Predicted_Purchases_12M"] = rfm["Predicted_Purchases_12M"].fillna(0)

# CLV tier
rfm["CLV_Tier"] = pd.qcut(rfm["Predicted_CLV_12M"].rank(method="first"), 3, labels=["Low", "Medium", "High"])

# ---------------------------------------------------------------------------
# 4. RFM SCORING + KMEANS SEGMENTATION
# ---------------------------------------------------------------------------
print("Segmenting customers (KMeans on RFM + CLV)...")
features = rfm[["Recency", "Frequency", "Monetary", "Predicted_CLV_12M"]].copy()
features_log = np.log1p(features)
scaler = StandardScaler()
X = scaler.fit_transform(features_log)

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
rfm["Cluster"] = kmeans.fit_predict(X)

# Label clusters by their RFM characteristics (higher freq/monetary/clv & lower recency = better)
cluster_profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary", "Predicted_CLV_12M"]].mean()
cluster_profile["score"] = (
    cluster_profile["Frequency"].rank() + cluster_profile["Monetary"].rank() +
    cluster_profile["Predicted_CLV_12M"].rank() - cluster_profile["Recency"].rank()
)
ranked = cluster_profile.sort_values("score", ascending=False).index.tolist()
labels = ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Hibernating"]
label_map = {cluster: labels[i] for i, cluster in enumerate(ranked)}
rfm["Segment"] = rfm["Cluster"].map(label_map)

# ---------------------------------------------------------------------------
# 5. PROPENSITY TO BUY (next ~90 days) — calibration/holdout split
# ---------------------------------------------------------------------------
print("Training propensity-to-buy model...")
CUTOFF = txn["Order_Date"].max() - timedelta(days=90)  # calibration window ends here
calib = df[df["Order_Date"] <= CUTOFF]
holdout = df[df["Order_Date"] > CUTOFF]

calib_rfm = calib.groupby("Customer_ID").agg(
    c_Recency=("Order_Date", lambda x: (CUTOFF - x.max()).days),
    c_Frequency=("Order_ID", "nunique"),
    c_Monetary=("Sales", "sum"),
    c_AOV=("Sales", "mean"),
    c_DiscountSum=("Discount", "sum"),
    c_Tenure=("Order_Date", lambda x: (CUTOFF - x.min()).days),
    c_CatDiversity=("Product_Category", "nunique"),
    c_ChannelDiversity=("Channel", "nunique"),
).reset_index()

target = holdout.groupby("Customer_ID").size().reset_index(name="future_orders")
target["Will_Purchase_Next_90D"] = 1

train_df = calib_rfm.merge(target[["Customer_ID", "Will_Purchase_Next_90D"]], on="Customer_ID", how="left")
train_df["Will_Purchase_Next_90D"] = train_df["Will_Purchase_Next_90D"].fillna(0).astype(int)
train_df = train_df.merge(prof, on="Customer_ID", how="left")
train_df = pd.get_dummies(train_df, columns=["Gender", "Acquisition_Channel"], drop_first=True)

feature_cols = [c for c in train_df.columns if c not in
                ["Customer_ID", "Will_Purchase_Next_90D"]]
X_train, X_test, y_train, y_test = train_test_split(
    train_df[feature_cols], train_df["Will_Purchase_Next_90D"],
    test_size=0.25, random_state=42, stratify=train_df["Will_Purchase_Next_90D"]
)
prop_model = XGBClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.08,
    subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", random_state=42
)
prop_model.fit(X_train, y_train)
auc = roc_auc_score(y_test, prop_model.predict_proba(X_test)[:, 1])
print(f"Propensity model AUC (holdout validation): {auc:.4f}")

# Now score ALL customers' propensity to purchase in the NEXT 90 days, using the
# most recent 90-day-equivalent feature window (i.e., using full history as "calibration")
full_feat = df.groupby("Customer_ID").agg(
    c_Recency=("Order_Date", lambda x: (SNAPSHOT_DATE - x.max()).days),
    c_Frequency=("Order_ID", "nunique"),
    c_Monetary=("Sales", "sum"),
    c_AOV=("Sales", "mean"),
    c_DiscountSum=("Discount", "sum"),
    c_Tenure=("Order_Date", lambda x: (SNAPSHOT_DATE - x.min()).days),
    c_CatDiversity=("Product_Category", "nunique"),
    c_ChannelDiversity=("Channel", "nunique"),
).reset_index()
full_feat = full_feat.merge(prof, on="Customer_ID", how="left")
full_feat = pd.get_dummies(full_feat, columns=["Gender", "Acquisition_Channel"], drop_first=True)
for col in feature_cols:
    if col not in full_feat.columns:
        full_feat[col] = 0
full_feat = full_feat[["Customer_ID"] + feature_cols]

# also score never-purchased customers (0 propensity from model since no txn features -> fill 0 baseline)
never_bought = prof[~prof["Customer_ID"].isin(df["Customer_ID"])].copy()

full_feat["Propensity_Score"] = prop_model.predict_proba(full_feat[feature_cols])[:, 1]
rfm = rfm.merge(full_feat[["Customer_ID", "Propensity_Score"]], on="Customer_ID", how="left")
rfm["Propensity_Score"] = rfm["Propensity_Score"].fillna(0)
rfm["Propensity_Tier"] = pd.cut(
    rfm["Propensity_Score"], bins=[-0.01, 0.33, 0.66, 1.0], labels=["Low", "Medium", "High"]
)

# Feature importance for interview talking points / dashboard
importances = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": prop_model.feature_importances_
}).sort_values("Importance", ascending=False)
importances.to_csv(f"{OUT}/propensity_feature_importance.csv", index=False)

with open(f"{OUT}/propensity_auc.txt", "w") as f:
    f.write(str(round(auc, 4)))

# ---------------------------------------------------------------------------
# 6. NEXT-BEST-OFFER ENGINE (rule-based, combines CLV + Propensity + Segment)
# ---------------------------------------------------------------------------
print("Building next-best-offer engine...")

def next_best_offer(row):
    clv, prop, seg, cat, ch = row["CLV_Tier"], row["Propensity_Tier"], row["Segment"], row["Preferred_Category"], row["Preferred_Channel"]
    if clv == "High" and prop == "High":
        offer = f"Premium loyalty upsell — early access to new {cat} arrivals"
        priority = "Immediate"
    elif clv == "High" and prop != "High":
        offer = f"Win-back VIP incentive — personalized {cat} discount to re-engage"
        priority = "High"
    elif clv == "Medium" and prop == "High":
        offer = f"Cross-sell bundle in {cat} + complementary category"
        priority = "High"
    elif clv == "Medium" and prop == "Medium":
        offer = f"Limited-time {cat} discount to lift order frequency"
        priority = "Medium"
    elif seg == "At Risk":
        offer = f"Reactivation offer — flat discount on {cat} before they churn"
        priority = "High"
    elif seg == "Hibernating":
        offer = "Low-cost reactivation email — no discount (low expected ROI)"
        priority = "Low"
    else:
        offer = f"Standard {cat} promotion via {ch}"
        priority = "Low"
    return pd.Series([offer, priority])

rfm[["Recommended_Offer", "Offer_Priority"]] = rfm.apply(next_best_offer, axis=1)

# Expected value of targeting = propensity * predicted CLV share (for prioritization/ROI)
rfm["Expected_Response_Value"] = rfm["Propensity_Score"] * rfm["Predicted_CLV_12M"]

# ---------------------------------------------------------------------------
# 7. ATTRIBUTION ANALYSIS (acquisition channel + order channel)
# ---------------------------------------------------------------------------
print("Running attribution analysis...")

acq_attribution = rfm.groupby("Acquisition_Channel").agg(
    Customers=("Customer_ID", "count"),
    Total_Revenue=("Monetary", "sum"),
    Avg_CLV=("Predicted_CLV_12M", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Propensity=("Propensity_Score", "mean"),
).reset_index()
acq_attribution["Revenue_per_Customer"] = acq_attribution["Total_Revenue"] / acq_attribution["Customers"]
acq_attribution = acq_attribution.sort_values("Total_Revenue", ascending=False)

order_channel_attribution = df.groupby("Channel").agg(
    Orders=("Order_ID", "nunique"),
    Revenue=("Sales", "sum"),
    Customers=("Customer_ID", "nunique"),
).reset_index()
order_channel_attribution["Revenue_per_Order"] = order_channel_attribution["Revenue"] / order_channel_attribution["Orders"]
order_channel_attribution["AOV_Rank"] = order_channel_attribution["Revenue_per_Order"].rank(ascending=False)
order_channel_attribution = order_channel_attribution.sort_values("Revenue", ascending=False)

# Simple regression-based incremental-revenue proxy: revenue ~ acquisition channel (controlling for tenure & region)
from sklearn.linear_model import LinearRegression
reg_df = rfm[["Monetary", "Tenure_Days", "Acquisition_Channel", "Region"]].copy()
reg_df = pd.get_dummies(reg_df, columns=["Acquisition_Channel", "Region"], drop_first=True)
X_reg = reg_df.drop(columns=["Monetary"])
y_reg = reg_df["Monetary"]
lr = LinearRegression().fit(X_reg, y_reg)
coefs = pd.DataFrame({"Feature": X_reg.columns, "Effect_on_Revenue": lr.coef_})
acq_coefs = coefs[coefs["Feature"].str.startswith("Acquisition_Channel_")].copy()
acq_coefs["Feature"] = acq_coefs["Feature"].str.replace("Acquisition_Channel_", "")
acq_coefs = acq_coefs.rename(columns={"Feature": "Acquisition_Channel"})
acq_coefs.to_csv(f"{OUT}/acquisition_channel_incremental_effect.csv", index=False)

acq_attribution.to_csv(f"{OUT}/acquisition_channel_attribution.csv", index=False)
order_channel_attribution.to_csv(f"{OUT}/order_channel_attribution.csv", index=False)

# ---------------------------------------------------------------------------
# 8. KPI SUMMARY + AUX TABLES FOR DASHBOARD
# ---------------------------------------------------------------------------
print("Saving KPI summary & auxiliary tables...")

kpis = {
    "Total_Customers": prof["Customer_ID"].nunique(),
    "Active_Customers": df["Customer_ID"].nunique(),
    "Total_Historical_Revenue": df["Sales"].sum(),
    "Total_Predicted_CLV_12M": rfm["Predicted_CLV_12M"].sum(),
    "Avg_CLV_per_Customer": rfm["Predicted_CLV_12M"].mean(),
    "High_Value_Customers": (rfm["CLV_Tier"] == "High").sum(),
    "High_Propensity_Customers": (rfm["Propensity_Tier"] == "High").sum(),
    "Propensity_Model_AUC": auc,
    "At_Risk_Customers": (rfm["Segment"] == "At Risk").sum(),
    "Champions": (rfm["Segment"] == "Champions").sum(),
    "Never_Purchased_Customers": len(never_bought),
    "Snapshot_Date": str(SNAPSHOT_DATE.date()),
}
pd.Series(kpis).to_csv(f"{OUT}/kpis.csv")

monthly_sales = df.groupby(df["Order_Date"].dt.to_period("M")).Sales.sum().reset_index()
monthly_sales["Order_Date"] = monthly_sales["Order_Date"].astype(str)
monthly_sales.to_csv(f"{OUT}/monthly_sales.csv", index=False)

category_sales = df.groupby("Product_Category").Sales.sum().reset_index().sort_values("Sales", ascending=False)
category_sales.to_csv(f"{OUT}/category_sales.csv", index=False)

region_sales = df.groupby("Region").Sales.sum().reset_index().sort_values("Sales", ascending=False)
region_sales.to_csv(f"{OUT}/region_sales.csv", index=False)

segment_summary = rfm.groupby("Segment").agg(
    Customers=("Customer_ID", "count"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean"),
    Avg_CLV=("Predicted_CLV_12M", "mean"),
    Total_CLV=("Predicted_CLV_12M", "sum"),
    Avg_Propensity=("Propensity_Score", "mean"),
).reset_index().sort_values("Total_CLV", ascending=False)

if len(never_bought) > 0:
    nb_row = pd.DataFrame([{
        "Segment": "Never Purchased", "Customers": len(never_bought),
        "Avg_Recency": np.nan, "Avg_Frequency": 0, "Avg_Monetary": 0,
        "Avg_CLV": 0, "Total_CLV": 0, "Avg_Propensity": 0
    }])
    segment_summary = pd.concat([segment_summary, nb_row], ignore_index=True)

segment_summary.to_csv(f"{OUT}/segment_summary.csv", index=False)

# Save the full customer-level table (core artifact for the dashboard + NBO engine)
final_cols = [
    "Customer_ID", "Segment", "CLV_Tier", "Propensity_Tier", "Propensity_Score",
    "Predicted_CLV_12M", "Predicted_Purchases_12M", "Prob_Alive",
    "Recency", "Frequency", "Monetary", "Avg_Order_Value", "Tenure_Days",
    "Preferred_Category", "Preferred_Channel", "Region", "Age", "Gender",
    "Acquisition_Channel", "Recommended_Offer", "Offer_Priority", "Expected_Response_Value"
]
master = rfm[final_cols].copy()

# Append acquired-but-never-purchased customers as their own segment (real business signal:
# marketing spent to acquire them but conversion never happened)
if len(never_bought) > 0:
    nb = never_bought.copy()
    nb["Segment"] = "Never Purchased"
    nb["CLV_Tier"] = "Low"
    nb["Propensity_Tier"] = "Low"
    nb["Propensity_Score"] = 0.0
    nb["Predicted_CLV_12M"] = 0.0
    nb["Predicted_Purchases_12M"] = 0.0
    nb["Prob_Alive"] = 0.0
    nb["Recency"] = np.nan
    nb["Frequency"] = 0
    nb["Monetary"] = 0.0
    nb["Avg_Order_Value"] = 0.0
    nb["Tenure_Days"] = np.nan
    nb["Preferred_Category"] = "N/A"
    nb["Preferred_Channel"] = "N/A"
    nb["Region"] = "N/A"
    nb["Recommended_Offer"] = "First-purchase incentive — welcome discount to drive first conversion"
    nb["Offer_Priority"] = "Medium"
    nb["Expected_Response_Value"] = 0.0
    master = pd.concat([master, nb[final_cols]], ignore_index=True)

master.to_csv(f"{OUT}/customer_master.csv", index=False)
print(f"Never-purchased customers appended: {len(never_bought)}")

print("\nPipeline complete.")
print(f"Customers scored: {len(rfm)}")
print(f"Propensity model AUC: {auc:.4f}")
print(f"Total predicted 12M CLV: {rfm['Predicted_CLV_12M'].sum():,.0f}")
print(rfm["Segment"].value_counts())
