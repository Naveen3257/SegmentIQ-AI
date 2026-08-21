"""
SegmentIQ AI — Predictive CLV & Prescriptive Marketing Intelligence Engine
A single-file Streamlit dashboard reading precomputed model outputs (see pipeline.py).
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import requests
import json

st.set_page_config(
    page_title="SegmentIQ AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# THEME
# ---------------------------------------------------------------------------
BG = "#F7F9FC"
SURFACE = "#FFFFFF"
SURFACE_2 = "#F1F5F9"
BORDER = "rgba(15,23,42,0.10)"
TEXT = "#172033"
MUTED = "#64748B"
GOLD = "#E8A33D"      # CLV / value
TEAL = "#2DD4BF"      # propensity / positive
CORAL = "#F0654B"     # at-risk / urgent
PERIWINKLE = "#7C9EF5"
GREY = "#6B6483"

SEGMENT_COLORS = {
    "Champions": GOLD,
    "Loyal Customers": TEAL,
    "Potential Loyalists": PERIWINKLE,
    "At Risk": CORAL,
    "Hibernating": GREY,
    "Never Purchased": "#443D5C",
}

st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
   html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    color: var(--text-color);
}}

h1, h2, h3, h4 {{
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -0.01em;
}}

.stApp {{
    background: var(--background-color);
    color: var(--text-color);
}}

section[data-testid="stSidebar"] {{
    background-color: var(--secondary-background-color);
    border-right: 1px solid rgba(128,128,128,0.20);
}}

.kpi-card {{
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.20);
    border-radius: 14px;
    padding: 18px 20px;
    height: 100%;
}}

.kpi-label {{
    color: var(--text-color);
    opacity: 0.70;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
}}

.kpi-value {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--text-color);
}}

.kpi-sub {{
    color: var(--text-color);
    opacity: 0.65;
    font-size: 0.75rem;
    margin-top: 4px;
}}

.insight-card {{
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.20);
    border-left: 4px solid var(--accent, {GOLD});
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 12px;
}}

.insight-title {{
    font-weight: 600;
    font-size: 0.95rem;
    margin-bottom: 4px;
    color: var(--text-color);
}}

.insight-body {{
    color: var(--text-color);
    opacity: 0.72;
    font-size: 0.88rem;
    line-height: 1.5;
}}

.offer-card {{
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.20);
    border-radius: 12px;
    padding: 18px 20px;
}}

.pill {{
    display: inline-block;
    padding: 3px 11px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}}

.stRadio [role="radiogroup"] label {{
    padding: 4px 0;
}}

hr {{
    border-color: rgba(128,128,128,0.20);
}}

.stDataFrame {{
    border-radius: 10px;
    overflow: hidden;
}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
@st.cache_data
def load_all():
    master = pd.read_csv("customer_master.csv")
    kpis = pd.read_csv("kpis.csv", index_col=0).iloc[:, 0].to_dict()
    monthly = pd.read_csv("monthly_sales.csv")
    category = pd.read_csv("category_sales.csv")
    region = pd.read_csv("region_sales.csv")
    segment_summary = pd.read_csv("segment_summary.csv")
    acq_attr = pd.read_csv("acquisition_channel_attribution.csv")
    acq_effect = pd.read_csv("acquisition_channel_incremental_effect.csv")
    order_attr = pd.read_csv("order_channel_attribution.csv")
    feat_imp = pd.read_csv("propensity_feature_importance.csv")
    with open("propensity_auc.txt") as f:
        auc = float(f.read().strip())
    return master, kpis, monthly, category, region, segment_summary, acq_attr, acq_effect, order_attr, feat_imp, auc

master, kpis, monthly, category, region, segment_summary, acq_attr, acq_effect, order_attr, feat_imp, auc = load_all()


def fmt_inr(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "—"
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e7:
        return f"{sign}₹{x/1e7:.2f} Cr"
    elif x >= 1e5:
        return f"{sign}₹{x/1e5:.2f} L"
    elif x >= 1e3:
        return f"{sign}₹{x/1e3:.1f}K"
    return f"{sign}₹{x:,.0f}"


def kpi_card(label, value, sub=""):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def plot_theme(fig, height=420):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter"),
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)")
    return fig


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎯 SegmentIQ AI")
    st.caption("Predictive CLV & Prescriptive Marketing Intelligence Engine")
    st.markdown("---")

    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Machine Learning Stack</div>
        <div style="font-size:0.85rem; line-height:1.9; color:{TEXT};">
        📌 CLV Model: <b>BG/NBD + Gamma-Gamma</b><br>
        📌 Segmentation: <b>K-Means (RFM)</b><br>
        📌 Propensity Model: <b>XGBoost</b><br>
        📌 Propensity AUC: <b>{auc:.3f}</b><br>
        📌 Customers Scored: <b>{int(kpis['Total_Customers']):,}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio("Navigation", [
        "🏠 Overview",
        "🧩 Customer Segmentation",
        "💰 CLV Prediction",
        "🎯 Propensity & Next-Best-Offer",
        "📡 Marketing Attribution",
        "✨ AI Personalized Campaigns",
        "🧮 ROI Simulator",
        "🔍 Customer Explorer",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.caption(f"Snapshot date: {kpis['Snapshot_Date']}")
    st.caption("Built for SegmentIQ AI — Marketing / Customer Analyst project")


# ---------------------------------------------------------------------------
# PAGE: OVERVIEW
# ---------------------------------------------------------------------------
if page == "🏠 Overview":
    st.title("SegmentIQ AI")
    st.markdown("##### AI-Powered Customer Lifetime Value & Prescriptive Marketing Intelligence")
    st.markdown(
        "<span style='color:{0}'>Predict who will buy, how much they're worth, and what to offer them next — "
        "before you spend a rupee on the wrong customer.</span>".format(MUTED),
        unsafe_allow_html=True
    )
    st.markdown("---")

    st.subheader("📊 Executive Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_card("Total Customers", f"{int(kpis['Total_Customers']):,}", f"{int(kpis['Active_Customers']):,} active")
    with c2:
        kpi_card("Historical Revenue", fmt_inr(kpis['Total_Historical_Revenue']), "Last 24 months")
    with c3:
        kpi_card("Predicted 12M CLV", fmt_inr(kpis['Total_Predicted_CLV_12M']), "Across full customer base")
    with c4:
        kpi_card("Avg CLV / Customer", fmt_inr(kpis['Avg_CLV_per_Customer']), "Next 12 months")
    with c5:
        kpi_card("Propensity Model AUC", f"{float(kpis['Propensity_Model_AUC']):.3f}", "Next-90-day purchase model")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("High-Value Customers", f"{int(kpis['High_Value_Customers']):,}", "Top CLV tier")
    with c2:
        kpi_card("High-Propensity Customers", f"{int(kpis['High_Propensity_Customers']):,}", "Likely to buy in 90 days")
    with c3:
        kpi_card("Never Purchased", f"{int(kpis['Never_Purchased_Customers']):,}", "Acquired, zero conversions")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📈 Revenue Trend")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["Order_Date"], y=monthly["Sales"], mode="lines",
        line=dict(color=GOLD, width=2.5), fill="tozeroy",
        fillcolor="rgba(232,163,61,0.08)", name="Monthly Revenue"
    ))
    fig.update_layout(title="Monthly Revenue (Jan 2024 – Dec 2025)")
    st.plotly_chart(plot_theme(fig, 360), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("🧠 AI-Generated Business Insights")

    top_segment = segment_summary.sort_values("Total_CLV", ascending=False).iloc[0]
    top_cat = category.sort_values("Sales", ascending=False).iloc[0]
    at_risk_clv = segment_summary[segment_summary.Segment == "At Risk"]["Total_CLV"].values[0]
    top_acq = acq_attr.sort_values("Revenue_per_Customer", ascending=False).iloc[0]

    colA, colB = st.columns(2)
    with colA:
        st.markdown(f"""
        <div class="insight-card" style="--accent:{GOLD};">
            <div class="insight-title">💎 Highest-Value Segment</div>
            <div class="insight-body"><b>{top_segment['Segment']}</b> ({int(top_segment['Customers']):,} customers) carries
            {fmt_inr(top_segment['Total_CLV'])} in predicted 12-month value — prioritize retention spend here first.</div>
        </div>
        <div class="insight-card" style="--accent:{PERIWINKLE};">
            <div class="insight-title">🛍️ Best-Performing Category</div>
            <div class="insight-body"><b>{top_cat['Product_Category']}</b> generated {fmt_inr(top_cat['Sales'])} in
            historical revenue — the dominant category across the base.</div>
        </div>
        """, unsafe_allow_html=True)
    with colB:
        st.markdown(f"""
        <div class="insight-card" style="--accent:{CORAL};">
            <div class="insight-title">⚠️ Revenue at Risk</div>
            <div class="insight-body">The <b>At Risk</b> segment ({int(segment_summary[segment_summary.Segment=='At Risk']['Customers'].values[0]):,} customers)
            still represents {fmt_inr(at_risk_clv)} in predicted value — a targeted win-back campaign protects this before it churns to zero.</div>
        </div>
        <div class="insight-card" style="--accent:{TEAL};">
            <div class="insight-title">📡 Most Efficient Acquisition Channel</div>
            <div class="insight-body"><b>{top_acq['Acquisition_Channel']}</b>-acquired customers generate the highest
            revenue per customer ({fmt_inr(top_acq['Revenue_per_Customer'])}) — a signal for where to shift acquisition budget.</div>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE: CUSTOMER SEGMENTATION
# ---------------------------------------------------------------------------
elif page == "🧩 Customer Segmentation":
    st.title("🧩 Customer Segmentation")
    st.caption("RFM behavioral foundation, clustered into actionable segments with K-Means")
    st.markdown("---")

    seg_counts = master["Segment"].value_counts().reindex(segment_summary["Segment"]).fillna(0)
    cols = st.columns(len(SEGMENT_COLORS))
    for i, (seg, color) in enumerate(SEGMENT_COLORS.items()):
        with cols[i]:
            n = int(master[master.Segment == seg].shape[0])
            st.markdown(f"""
            <div class="kpi-card" style="border-top: 3px solid {color};">
                <div class="kpi-label">{seg}</div>
                <div class="kpi-value" style="font-size:1.35rem;">{n:,}</div>
                <div class="kpi-sub">{n/len(master)*100:.1f}% of base</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Recency vs Frequency (bubble = predicted CLV)")
        plot_df = master[master.Segment != "Never Purchased"].sample(min(3000, len(master)), random_state=1)
        fig = px.scatter(
            plot_df, x="Recency", y="Frequency", color="Segment", size="Predicted_CLV_12M",
            color_discrete_map=SEGMENT_COLORS, opacity=0.65, size_max=28,
            hover_data=["Customer_ID", "Monetary"]
        )
        st.plotly_chart(plot_theme(fig, 460), use_container_width=True)
    with c2:
        st.subheader("Total Predicted CLV by Segment")
        seg_sorted = segment_summary.sort_values("Total_CLV", ascending=True)
        fig = go.Figure(go.Bar(
            x=seg_sorted["Total_CLV"], y=seg_sorted["Segment"], orientation="h",
            marker_color=[SEGMENT_COLORS.get(s, GREY) for s in seg_sorted["Segment"]],
            text=[fmt_inr(v) for v in seg_sorted["Total_CLV"]], textposition="outside"
        ))
        st.plotly_chart(plot_theme(fig, 460), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📋 Segment Profiles")
    display_seg = segment_summary.copy()
    for c in ["Avg_Recency", "Avg_Frequency", "Avg_Monetary", "Avg_CLV", "Total_CLV", "Avg_Propensity"]:
        display_seg[c] = display_seg[c].round(2)
    st.dataframe(display_seg, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="insight-card" style="--accent:{0};">
        <div class="insight-title">How to read this</div>
        <div class="insight-body">
        <b>Champions</b> buy often, recently, and spend the most — protect them with loyalty perks, not discounts.<br>
        <b>Loyal Customers</b> and <b>Potential Loyalists</b> are the growth engine — small nudges (cross-sell, bundles) compound.<br>
        <b>At Risk</b> customers were valuable but are going quiet — this is the highest-ROI segment to win back before they hibernate.<br>
        <b>Hibernating</b> and <b>Never Purchased</b> customers have low near-term expected value — reserve low-cost channels (email) for them.
        </div>
    </div>
    """.format(GOLD), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE: CLV PREDICTION
# ---------------------------------------------------------------------------
elif page == "💰 CLV Prediction":
    st.title("💰 Customer Lifetime Value Prediction")
    st.caption("BG/NBD (purchase frequency) + Gamma-Gamma (spend per transaction) — the industry-standard probabilistic CLV approach")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Predicted CLV (12M)", fmt_inr(kpis["Total_Predicted_CLV_12M"]))
    with c2:
        kpi_card("Avg CLV per Customer", fmt_inr(kpis["Avg_CLV_per_Customer"]))
    with c3:
        kpi_card("High-CLV Customers", f"{int(kpis['High_Value_Customers']):,}", "Top tier (33rd pct+)")
    with c4:
        median_clv = master["Predicted_CLV_12M"].median()
        kpi_card("Median CLV", fmt_inr(median_clv))

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("CLV Distribution")
        clv_plot = master[master["Predicted_CLV_12M"] > 0]["Predicted_CLV_12M"]
        clv_plot = clv_plot[clv_plot < clv_plot.quantile(0.98)]
        fig = go.Figure(go.Histogram(x=clv_plot, nbinsx=50, marker_color=GOLD, opacity=0.85))
        fig.update_layout(title="Predicted 12-Month CLV (98th percentile capped for readability)",
                           xaxis_title="Predicted CLV (₹)", yaxis_title="Customers")
        st.plotly_chart(plot_theme(fig, 400), use_container_width=True)
    with c2:
        st.subheader("CLV Tier Breakdown")
        tier_counts = master["CLV_Tier"].value_counts().reindex(["Low", "Medium", "High"])
        fig = go.Figure(go.Pie(
            labels=tier_counts.index, values=tier_counts.values, hole=0.55,
            marker_colors=[GREY, PERIWINKLE, GOLD]
        ))
        fig.update_layout(title="Customers by CLV Tier")
        st.plotly_chart(plot_theme(fig, 400), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Probability Still Active vs Recency")
        pa = master[master.Segment != "Never Purchased"].sample(min(2500, len(master)), random_state=2)
        fig = px.scatter(pa, x="Recency", y="Prob_Alive", color="Segment",
                          color_discrete_map=SEGMENT_COLORS, opacity=0.6)
        fig.update_layout(yaxis_title="P(customer still active)")
        st.plotly_chart(plot_theme(fig, 380), use_container_width=True)
    with c2:
        st.subheader("Top 15 Customers by Predicted CLV")
        top15 = master.sort_values("Predicted_CLV_12M", ascending=False).head(15)[
            ["Customer_ID", "Segment", "Predicted_CLV_12M", "Frequency", "Monetary", "Propensity_Tier"]
        ].copy()
        top15["Predicted_CLV_12M"] = top15["Predicted_CLV_12M"].apply(fmt_inr)
        top15["Monetary"] = top15["Monetary"].apply(fmt_inr)
        st.dataframe(top15, use_container_width=True, hide_index=True, height=380)

    st.markdown(f"""
    <div class="insight-card" style="--accent:{GOLD};">
        <div class="insight-title">Why BG/NBD + Gamma-Gamma over a simple average-order-value estimate</div>
        <div class="insight-body">
        A naive CLV (avg order value × historical frequency) assumes every customer keeps behaving exactly as before.
        BG/NBD separately models <b>whether a customer is still "alive"</b> (hasn't silently churned) and how often an
        active customer transacts, while Gamma-Gamma models the <b>expected spend per transaction independent of frequency</b>.
        Multiplying these gives a probabilistic, forward-looking CLV that naturally discounts customers who've gone quiet —
        exactly the rigor a BFSI, D2C, or subscription business expects from a real CLV model.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE: PROPENSITY & NEXT-BEST-OFFER
# ---------------------------------------------------------------------------
elif page == "🎯 Propensity & Next-Best-Offer":
    st.title("🎯 Propensity to Buy & Next-Best-Offer Engine")
    st.caption("XGBoost classifier trained on a calibration/holdout split — predicts purchase likelihood in the next 90 days")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("Model AUC (holdout)", f"{auc:.3f}", "Validated on true future purchases")
    with c2:
        kpi_card("High-Propensity Customers", f"{int(kpis['High_Propensity_Customers']):,}")
    with c3:
        immediate = (master["Offer_Priority"] == "Immediate").sum()
        high_p = (master["Offer_Priority"] == "High").sum()
        kpi_card("Immediate + High Priority Offers", f"{immediate + high_p:,}", "Act on these first")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.subheader("What Drives Propensity")
        fi = feat_imp.sort_values("Importance", ascending=True).tail(10)
        fig = go.Figure(go.Bar(x=fi["Importance"], y=fi["Feature"], orientation="h", marker_color=TEAL))
        st.plotly_chart(plot_theme(fig, 420), use_container_width=True)
    with c2:
        st.subheader("Propensity Score Distribution by Segment")
        pd_plot = master[master.Segment != "Never Purchased"]
        fig = px.violin(pd_plot, x="Segment", y="Propensity_Score", color="Segment",
                         color_discrete_map=SEGMENT_COLORS, box=True, points=False)
        fig.update_layout(showlegend=False)
        st.plotly_chart(plot_theme(fig, 420), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📋 Next-Best-Offer Assignments")
    f1, f2, f3 = st.columns(3)
    with f1:
        seg_filter = st.multiselect("Segment", options=sorted(master.Segment.unique()), default=[])
    with f2:
        priority_filter = st.multiselect("Priority", options=["Immediate", "High", "Medium", "Low"], default=[])
    with f3:
        clv_filter = st.multiselect("CLV Tier", options=["High", "Medium", "Low"], default=[])

    nbo_df = master.copy()
    if seg_filter:
        nbo_df = nbo_df[nbo_df.Segment.isin(seg_filter)]
    if priority_filter:
        nbo_df = nbo_df[nbo_df.Offer_Priority.isin(priority_filter)]
    if clv_filter:
        nbo_df = nbo_df[nbo_df.CLV_Tier.isin(clv_filter)]

    nbo_display = nbo_df.sort_values("Expected_Response_Value", ascending=False).head(200)[
        ["Customer_ID", "Segment", "CLV_Tier", "Propensity_Tier", "Recommended_Offer", "Offer_Priority", "Expected_Response_Value"]
    ].copy()
    nbo_display["Expected_Response_Value"] = nbo_display["Expected_Response_Value"].apply(fmt_inr)
    st.caption(f"Showing top 200 of {len(nbo_df):,} matching customers, ranked by expected response value")
    st.dataframe(nbo_display, use_container_width=True, hide_index=True, height=420)


# ---------------------------------------------------------------------------
# PAGE: MARKETING ATTRIBUTION
# ---------------------------------------------------------------------------
elif page == "📡 Marketing Attribution":
    st.title("📡 Marketing Attribution")
    st.caption("Which acquisition channels and purchase channels actually drive revenue — controlling for other factors")
    st.markdown("---")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Revenue by Acquisition Channel")
        aa = acq_attr.sort_values("Total_Revenue", ascending=True)
        fig = go.Figure(go.Bar(x=aa["Total_Revenue"], y=aa["Acquisition_Channel"], orientation="h",
                                marker_color=PERIWINKLE, text=[fmt_inr(v) for v in aa["Total_Revenue"]],
                                textposition="outside"))
        st.plotly_chart(plot_theme(fig, 380), use_container_width=True)
    with c2:
        st.subheader("Revenue per Customer by Acquisition Channel")
        aa2 = acq_attr.sort_values("Revenue_per_Customer", ascending=True)
        fig = go.Figure(go.Bar(x=aa2["Revenue_per_Customer"], y=aa2["Acquisition_Channel"], orientation="h",
                                marker_color=TEAL, text=[fmt_inr(v) for v in aa2["Revenue_per_Customer"]],
                                textposition="outside"))
        fig.update_layout(title="Efficiency (revenue ÷ customers acquired)")
        st.plotly_chart(plot_theme(fig, 380), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Incremental Revenue Effect (regression-controlled)")
        eff = acq_effect.sort_values("Effect_on_Revenue")
        colors = [CORAL if v < 0 else TEAL for v in eff["Effect_on_Revenue"]]
        fig = go.Figure(go.Bar(x=eff["Effect_on_Revenue"], y=eff["Acquisition_Channel"], orientation="h",
                                marker_color=colors))
        fig.update_layout(title="Effect on customer revenue vs. baseline channel, controlling for tenure & region")
        st.plotly_chart(plot_theme(fig, 380), use_container_width=True)
        st.caption("A simple linear regression of customer revenue on acquisition channel, tenure, and region — "
                   "isolates each channel's association with revenue rather than just raw totals.")
    with c2:
        st.subheader("Order Channel Performance")
        oc = order_attr.copy()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=oc["Channel"], y=oc["Revenue"], name="Revenue", marker_color=GOLD, yaxis="y"))
        fig.add_trace(go.Scatter(x=oc["Channel"], y=oc["Revenue_per_Order"], name="Revenue/Order",
                                  yaxis="y2", marker_color=CORAL, mode="lines+markers"))
        fig.update_layout(
            yaxis=dict(title="Total Revenue"),
            yaxis2=dict(title="Revenue per Order", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.15)
        )
        st.plotly_chart(plot_theme(fig, 380), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📋 Full Attribution Tables")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Acquisition Channel**")
        disp = acq_attr.copy()
        disp["Total_Revenue"] = disp["Total_Revenue"].apply(fmt_inr)
        disp["Revenue_per_Customer"] = disp["Revenue_per_Customer"].apply(fmt_inr)
        disp["Avg_CLV"] = disp["Avg_CLV"].apply(fmt_inr)
        st.dataframe(disp, use_container_width=True, hide_index=True)
    with t2:
        st.markdown("**Order (Purchase) Channel**")
        disp2 = order_attr.copy()
        disp2["Revenue"] = disp2["Revenue"].apply(fmt_inr)
        disp2["Revenue_per_Order"] = disp2["Revenue_per_Order"].apply(fmt_inr)
        st.dataframe(disp2, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE: AI PERSONALIZED CAMPAIGNS
# ---------------------------------------------------------------------------
elif page == "✨ AI Personalized Campaigns":
    st.title("✨ AI-Generated Personalized Campaign Content")
    st.caption("LLM-drafted subject lines and offer copy, grounded in each customer's segment, CLV tier, and propensity driver")
    st.markdown("---")

    with st.expander("⚙️ Optional: connect a live LLM (Anthropic API key)", expanded=False):
        st.markdown(
            "Paste an Anthropic API key to generate live copy with Claude. "
            "Without a key, the app uses a rule-based template generator so the dashboard stays fully functional standalone."
        )
        api_key = st.text_input("Anthropic API Key", type="password", label_visibility="collapsed",
                                 placeholder="sk-ant-...")

    def template_copy(row):
        seg, cat, ch, clv_tier, prop_tier = (row["Segment"], row["Preferred_Category"], row["Preferred_Channel"],
                                              row["CLV_Tier"], row["Propensity_Tier"])
        templates = {
            "Champions": (f"You've earned first access, {{name}}",
                          f"As one of our top customers, you get early access to new {cat} arrivals plus a dedicated "
                          f"concierge line. No discount needed — just priority."),
            "Loyal Customers": (f"A little something in {cat}, just for you",
                                 f"We noticed you love {cat}. Here's a bundle offer combining it with a category you "
                                 f"haven't tried yet — built around what you already buy."),
            "Potential Loyalists": (f"Your next {cat} favorite is waiting",
                                     f"You're close to becoming one of our best customers. This cross-sell offer in "
                                     f"{cat} is designed to get you there faster."),
            "At Risk": (f"We miss you — here's 15% back on {cat}",
                        f"It's been a while. Before you go, here's a meaningful discount on {cat} to bring you back — "
                        f"this offer expires in 7 days."),
            "Hibernating": (f"Still thinking about {cat}?",
                             f"A simple reminder of what you liked last time. No pressure, no discount — just in case "
                             f"you're ready."),
            "Never Purchased": (f"Welcome — here's 10% off your first order",
                                 f"You signed up but haven't ordered yet. Here's a low-friction incentive to try "
                                 f"{cat if cat != 'N/A' else 'your first product'} on us."),
        }
        subject, body = templates.get(seg, (f"An offer for you", f"Check out our latest {cat} picks."))
        return subject, body

    def claude_copy(row, key):
        prompt = (
            f"Write a short marketing email in JSON with keys 'subject' and 'body' (body under 40 words), "
            f"for a customer in the '{row['Segment']}' segment, CLV tier '{row['CLV_Tier']}', "
            f"propensity tier '{row['Propensity_Tier']}', preferred category '{row['Preferred_Category']}', "
            f"preferred channel '{row['Preferred_Channel']}'. Tone should match the segment: warm and low-pressure "
            f"for high-value loyal customers, urgent but respectful for at-risk customers, low-cost/no-discount for "
            f"hibernating customers. Respond ONLY with the JSON object, no preamble, no markdown fences."
        )
        try:
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 300,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=20,
            )
            resp.raise_for_status()
            text = resp.json()["content"][0]["text"].strip()
            text = text.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(text)
            return parsed.get("subject", ""), parsed.get("body", "")
        except Exception:
            return template_copy(row)

    st.subheader("Preview by Segment")
    seg_pick = st.selectbox("Choose a segment to preview", options=sorted(SEGMENT_COLORS.keys()))
    sample_customers = master[master.Segment == seg_pick].sort_values("Predicted_CLV_12M", ascending=False)

    if len(sample_customers) > 0:
        sample_row = sample_customers.iloc[0]
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"""
            <div class="offer-card">
                <div class="kpi-label">Sample Customer</div>
                <b>{sample_row['Customer_ID']}</b><br><br>
                Segment: <b>{sample_row['Segment']}</b><br>
                CLV Tier: <b>{sample_row['CLV_Tier']}</b><br>
                Propensity: <b>{sample_row['Propensity_Tier']}</b><br>
                Preferred Category: <b>{sample_row['Preferred_Category']}</b><br>
                Preferred Channel: <b>{sample_row['Preferred_Channel']}</b><br>
                Predicted CLV (12M): <b>{fmt_inr(sample_row['Predicted_CLV_12M'])}</b>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            generate = st.button("✨ Generate Personalized Campaign Copy", type="primary")
            if generate:
                with st.spinner("Generating..."):
                    if api_key:
                        subj, body = claude_copy(sample_row, api_key)
                    else:
                        subj, body = template_copy(sample_row)
                st.markdown(f"""
                <div class="offer-card" style="border-left: 4px solid {SEGMENT_COLORS.get(seg_pick, GOLD)};">
                    <div class="kpi-label">Subject Line</div>
                    <div style="font-size:1.05rem; font-weight:600; margin-bottom:14px;">{subj}</div>
                    <div class="kpi-label">Body</div>
                    <div style="color:{MUTED};">{body}</div>
                </div>
                """, unsafe_allow_html=True)
                if not api_key:
                    st.caption("Generated using the rule-based template engine (no API key provided).")
            else:
                st.info("Click the button to generate personalized copy for this customer.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Bulk Preview Across All Segments")
    if st.button("Generate template copy for every segment"):
        rows = []
        for seg in SEGMENT_COLORS:
            seg_customers = master[master.Segment == seg]
            if len(seg_customers) == 0:
                continue
            row = seg_customers.iloc[0]
            subj, body = template_copy(row)
            rows.append({"Segment": seg, "Subject": subj, "Body": body})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE: ROI SIMULATOR
# ---------------------------------------------------------------------------
elif page == "🧮 ROI Simulator":
    st.title("🧮 Campaign ROI Simulator")
    st.caption("Broadcast-to-everyone vs. AI-prescribed targeting — quantify the incremental revenue and reduced wasted spend")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        cost_per_contact = st.slider("Cost per contact (₹)", 5, 200, 25, step=5)
    with c2:
        uplift_multiplier = st.slider("Campaign response uplift multiplier", 0.5, 3.0, 1.3, step=0.1,
                                       help="How much the offer boosts a customer's baseline propensity to respond")
    with c3:
        discount_cost_pct = st.slider("Discount/incentive cost (% of revenue)", 0, 40, 12, step=1)

    top_n = st.slider("Number of customers to target (AI-prescribed)", 500, min(8000, len(master)), 2000, step=250)

    total_customers = len(master)
    avg_expected_value = master["Expected_Response_Value"].mean()

    # Broadcast: contact everyone, uses population-average expected value
    revenue_broadcast = total_customers * avg_expected_value * uplift_multiplier
    cost_broadcast = total_customers * cost_per_contact
    discount_broadcast = revenue_broadcast * (discount_cost_pct / 100)
    net_broadcast = revenue_broadcast - cost_broadcast - discount_broadcast

    # Targeted: contact only the top-N by expected response value
    targeted_customers = master.sort_values("Expected_Response_Value", ascending=False).head(top_n)
    revenue_targeted = targeted_customers["Expected_Response_Value"].sum() * uplift_multiplier
    cost_targeted = top_n * cost_per_contact
    discount_targeted = revenue_targeted * (discount_cost_pct / 100)
    net_targeted = revenue_targeted - cost_targeted - discount_targeted

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
        <div class="offer-card">
            <div class="kpi-label">📢 Broadcast to Everyone</div>
            <div style="font-size:1.1rem; margin: 8px 0;">Customers contacted: <b>{total_customers:,}</b></div>
            Expected revenue: <b>{fmt_inr(revenue_broadcast)}</b><br>
            Contact cost: <b>{fmt_inr(cost_broadcast)}</b><br>
            Discount cost: <b>{fmt_inr(discount_broadcast)}</b><br>
            <hr>
            Net profit: <b style="color:{TEAL if net_broadcast > 0 else CORAL};">{fmt_inr(net_broadcast)}</b>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="offer-card" style="border-left: 4px solid {GOLD};">
            <div class="kpi-label">🎯 AI-Prescribed Targeting</div>
            <div style="font-size:1.1rem; margin: 8px 0;">Customers contacted: <b>{top_n:,}</b></div>
            Expected revenue: <b>{fmt_inr(revenue_targeted)}</b><br>
            Contact cost: <b>{fmt_inr(cost_targeted)}</b><br>
            Discount cost: <b>{fmt_inr(discount_targeted)}</b><br>
            <hr>
            Net profit: <b style="color:{TEAL if net_targeted > 0 else CORAL};">{fmt_inr(net_targeted)}</b>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    improvement = net_targeted - net_broadcast
    roi_broadcast = (net_broadcast / cost_broadcast * 100) if cost_broadcast else 0
    roi_targeted = (net_targeted / cost_targeted * 100) if cost_targeted else 0

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Broadcast", x=["Cost", "Revenue", "Net Profit"],
                          y=[cost_broadcast, revenue_broadcast, net_broadcast], marker_color=GREY))
    fig.add_trace(go.Bar(name="AI-Targeted", x=["Cost", "Revenue", "Net Profit"],
                          y=[cost_targeted, revenue_targeted, net_targeted], marker_color=GOLD))
    fig.update_layout(barmode="group", title="Broadcast vs. AI-Targeted — Cost, Revenue & Net Profit")
    st.plotly_chart(plot_theme(fig, 420), use_container_width=True)

    st.markdown(f"""
    <div class="insight-card" style="--accent:{GOLD if improvement > 0 else CORAL};">
        <div class="insight-title">Simulated Outcome</div>
        <div class="insight-body">
        Targeting the top <b>{top_n:,}</b> customers by expected response value uses <b>{(1 - top_n/total_customers)*100:.0f}% less spend</b>
        than broadcasting to everyone, while producing a net profit difference of <b>{fmt_inr(improvement)}</b>
        ({'higher' if improvement > 0 else 'lower'} than broadcast).
        Broadcast ROI: <b>{roi_broadcast:.0f}%</b> · Targeted ROI: <b>{roi_targeted:.0f}%</b>.
        <br><br><i>These are illustrative estimates based on model-predicted expected value, not a completed A/B test —
        validate with a holdout control group before scaling budget.</i>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE: CUSTOMER EXPLORER
# ---------------------------------------------------------------------------
elif page == "🔍 Customer Explorer":
    st.title("🔍 Customer Explorer")
    st.caption("Look up any individual customer's full predictive + prescriptive profile")
    st.markdown("---")

    cust_id = st.selectbox("Select a Customer ID", options=sorted(master["Customer_ID"].unique()))
    row = master[master["Customer_ID"] == cust_id].iloc[0]

    color = SEGMENT_COLORS.get(row["Segment"], GOLD)
    c1, c2, c3 = st.columns([1.3, 1, 1])
    with c1:
        st.markdown(f"""
        <div class="offer-card" style="border-left: 4px solid {color};">
            <div class="kpi-label">Customer</div>
            <div style="font-size:1.3rem; font-weight:700; font-family:'Space Grotesk';">{cust_id}</div>
            <span class="pill" style="background:{color}22; color:{color};">{row['Segment']}</span>
            <br><br>
            Age: <b>{row['Age']}</b> &nbsp;·&nbsp; Gender: <b>{row['Gender']}</b><br>
            Region: <b>{row['Region']}</b><br>
            Acquisition Channel: <b>{row['Acquisition_Channel']}</b><br>
            Preferred Category: <b>{row['Preferred_Category']}</b><br>
            Preferred Purchase Channel: <b>{row['Preferred_Channel']}</b>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        kpi_card("Predicted CLV (12M)", fmt_inr(row["Predicted_CLV_12M"]), f"Tier: {row['CLV_Tier']}")
        st.markdown("<br>", unsafe_allow_html=True)
        kpi_card("Propensity Score", f"{row['Propensity_Score']:.2f}", f"Tier: {row['Propensity_Tier']}")
    with c3:
        kpi_card("Historical Spend", fmt_inr(row["Monetary"]), f"{int(row['Frequency'])} orders")
        st.markdown("<br>", unsafe_allow_html=True)
        prob_alive = row["Prob_Alive"] if not pd.isna(row["Prob_Alive"]) else 0
        kpi_card("P(Still Active)", f"{prob_alive*100:.0f}%", f"Recency: {row['Recency']:.0f} days" if not pd.isna(row['Recency']) else "No purchase history")

    st.markdown("<br>", unsafe_allow_html=True)
    priority_color = {"Immediate": CORAL, "High": GOLD, "Medium": PERIWINKLE, "Low": GREY}.get(row["Offer_Priority"], GREY)
    st.markdown(f"""
    <div class="offer-card" style="border-left: 4px solid {priority_color};">
        <div class="kpi-label">Recommended Next-Best-Offer</div>
        <div style="font-size:1.1rem; font-weight:600; margin: 6px 0 10px 0;">{row['Recommended_Offer']}</div>
        <span class="pill" style="background:{priority_color}22; color:{priority_color};">Priority: {row['Offer_Priority']}</span>
        <span style="margin-left:14px; color:{MUTED};">Expected response value: <b>{fmt_inr(row['Expected_Response_Value'])}</b></span>
    </div>
    """, unsafe_allow_html=True)
