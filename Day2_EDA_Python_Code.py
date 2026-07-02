"""
DAY 2: DESCRIPTIVE STATISTICS AND EXPLORATORY DATA ANALYSIS (EDA)
====================================================================
Input : data/Citizen_Service_CLEANED.xlsx
Output: charts/*.png, printed statistical summary
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 130
CHART_DIR = "/home/claude/project/charts"

df = pd.read_excel("/home/claude/project/data/Citizen_Service_CLEANED.xlsx", parse_dates=["Created_Date", "Closed_Date"])

# ---------------------------------------------------------------------------
# 1. Service Request Analysis
# ---------------------------------------------------------------------------
print("Total Requests:", len(df))
print("\nRequests by Agency:\n", df["Agency"].value_counts())
print("\nRequests by Borough:\n", df["Borough"].value_counts())
print("\nRequests by Priority:\n", df["Priority"].value_counts())
print("\nRequests by Channel:\n", df["Channel"].value_counts())

monthly = df.groupby(df["Created_Date"].dt.to_period("M")).size()

# ---------------------------------------------------------------------------
# 2. Processing Efficiency Analysis
# ---------------------------------------------------------------------------
closed = df[df["Resolution_Status"] == "Resolved"]
print("\n--- Processing Time (days), Resolved requests ---")
print("Mean:", round(closed["Processing_Time_Days"].mean(), 2))
print("Median:", round(closed["Processing_Time_Days"].median(), 2))
print("Min:", round(closed["Processing_Time_Days"].min(), 2))
print("Max:", round(closed["Processing_Time_Days"].max(), 2))
print("Std Dev:", round(closed["Processing_Time_Days"].std(), 2))

delay_pct = (closed["Delay_Flag"] == "Delayed").mean() * 100
print(f"\nDelayed requests: {delay_pct:.1f}%")
resolution_rate = (df["Resolution_Status"] == "Resolved").mean() * 100
print(f"Overall Resolution Rate: {resolution_rate:.1f}%")

# ---------------------------------------------------------------------------
# 3. Citizen Feedback Analysis
# ---------------------------------------------------------------------------
print("\nSatisfaction Score distribution:\n", closed["Satisfaction_Score"].value_counts().sort_index())
print("\nSatisfaction Category distribution:\n", closed["Satisfaction_Category"].value_counts())

# ---------------------------------------------------------------------------
# 4. Statistical Analysis (mean, median, mode, std, var, range)
# ---------------------------------------------------------------------------
def full_stats(series, name):
    s = series.dropna()
    return {
        "Metric": name, "Mean": round(s.mean(), 2), "Median": round(s.median(), 2),
        "Mode": round(s.mode().iloc[0], 2) if not s.mode().empty else np.nan,
        "Std Dev": round(s.std(), 2), "Variance": round(s.var(), 2),
        "Range": round(s.max() - s.min(), 2)
    }

stats_table = pd.DataFrame([
    full_stats(closed["Processing_Time_Days"], "Processing_Time_Days"),
    full_stats(closed["Satisfaction_Score"], "Satisfaction_Score"),
    full_stats(closed["Service_Efficiency_Score"], "Service_Efficiency_Score"),
])
print("\n=== Statistical Summary Table ===\n", stats_table)
stats_table.to_csv("/home/claude/project/outputs/Day2_Statistical_Summary.csv", index=False)

# ---------------------------------------------------------------------------
# 5. VISUALIZATIONS
# ---------------------------------------------------------------------------

# Bar chart: Requests by Agency
plt.figure(figsize=(9, 5))
order = df["Agency"].value_counts().index
sns.countplot(data=df, y="Agency", order=order, palette="viridis")
plt.title("Service Requests by Department/Agency")
plt.xlabel("Number of Requests"); plt.ylabel("")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/01_requests_by_agency.png"); plt.close()

# Bar chart: Requests by Borough
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Borough", order=df["Borough"].value_counts().index, palette="mako")
plt.title("Service Requests by Borough")
plt.xticks(rotation=20); plt.ylabel("Number of Requests")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/02_requests_by_borough.png"); plt.close()

# Line chart: Monthly trend
plt.figure(figsize=(10, 5))
monthly.index = monthly.index.astype(str)
plt.plot(monthly.index, monthly.values, marker="o", color="#2C6E91")
plt.xticks(rotation=60)
plt.title("Monthly Service Request Trend")
plt.ylabel("Number of Requests")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/03_monthly_trend.png"); plt.close()

# Pie chart: Resolution Status
plt.figure(figsize=(6, 6))
df["Resolution_Status"].value_counts().plot.pie(autopct="%1.1f%%", colors=["#4CAF50", "#E57373"], ylabel="")
plt.title("Resolution Status Distribution")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/04_resolution_status_pie.png"); plt.close()

# Pie chart: Delay Flag among resolved
plt.figure(figsize=(6, 6))
closed["Delay_Flag"].value_counts().plot.pie(autopct="%1.1f%%", colors=["#66BB6A", "#EF5350"], ylabel="")
plt.title("On-Time vs Delayed (Resolved Requests)")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/05_delay_pie.png"); plt.close()

# Histogram: Processing Time
plt.figure(figsize=(9, 5))
sns.histplot(closed["Processing_Time_Days"], bins=30, kde=True, color="#5C6BC0")
plt.title("Distribution of Processing Time (Days)")
plt.xlabel("Processing Time (Days)")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/06_processing_time_hist.png"); plt.close()

# Box plot: Processing time by Agency
plt.figure(figsize=(10, 6))
sns.boxplot(data=closed, x="Processing_Time_Days", y="Agency", palette="Set2")
plt.title("Processing Time by Department (Box Plot)")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/07_boxplot_processing_by_agency.png"); plt.close()

# Box plot: Satisfaction by Priority
plt.figure(figsize=(8, 5))
sns.boxplot(data=closed, x="Priority", y="Satisfaction_Score",
            order=["Low", "Medium", "High", "Critical"], palette="coolwarm")
plt.title("Satisfaction Score by Priority Level")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/08_boxplot_satisfaction_by_priority.png"); plt.close()

# Correlation heatmap
plt.figure(figsize=(7, 6))
num_cols = ["Processing_Time_Days", "SLA_Target_Days", "Satisfaction_Score", "Service_Efficiency_Score"]
corr = closed[num_cols].corr()
sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, fmt=".2f")
plt.title("Correlation Heatmap - Efficiency Metrics")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/09_correlation_heatmap.png"); plt.close()

# Bar: Delay rate by Agency
delay_by_agency = closed.groupby("Agency")["Delay_Flag"].apply(lambda x: (x == "Delayed").mean() * 100).sort_values(ascending=False)
plt.figure(figsize=(9, 5))
delay_by_agency.plot(kind="barh", color="#EF6C00")
plt.title("Delay Rate (%) by Department")
plt.xlabel("Delay Rate (%)")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/10_delay_rate_by_agency.png"); plt.close()

print("\nAll Day 2 charts saved to charts/ directory.")
print("\nDelay rate by agency:\n", delay_by_agency.round(1))
