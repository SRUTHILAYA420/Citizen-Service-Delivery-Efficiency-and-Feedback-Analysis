"""
DAY 1: DATA INTEGRATION AND PREPROCESSING (ETL)
=================================================
Input : data/Citizen_Service_RAW_SIMULATED.xlsx (dirty)
        data/Citizens_Master_SIMULATED.xlsx
Output: data/Citizen_Service_CLEANED.xlsx (fact-ready, with calculated fields)
        outputs/StarSchema.xlsx (Fact + 6 Dimension tables)
"""
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


def find_file(filename: str) -> Path:
    search_roots = [
        Path.cwd(),
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent / "data",
        Path(r"C:\Users\sruth\Downloads\files"),
        Path(r"C:\Users\sruth\Downloads"),
    ]
    for root in search_roots:
        candidate = root / filename
        if candidate.exists():
            return candidate

    for root in [Path(r"C:\Users\sruth"), Path(r"C:\Users\sruth\Downloads")]:
        matches = list(root.rglob(filename))
        if matches:
            return matches[0]

    raise FileNotFoundError(f"Could not find {filename}")


script_dir = Path(__file__).resolve().parent
data_dir = script_dir / "data"
output_dir = script_dir / "outputs"
data_dir.mkdir(exist_ok=True)
output_dir.mkdir(exist_ok=True)

raw_path = find_file("Citizen_Service_RAW_SIMULATED.xlsx")
raw_target = data_dir / raw_path.name
if not raw_target.exists():
    shutil.copy2(raw_path, raw_target)

citizens_path = None
try:
    citizens_path = find_file("Citizens_Master_SIMULATED.xlsx")
except FileNotFoundError:
    citizens_path = None

raw = pd.read_excel(raw_target)
if citizens_path is not None:
    citizens = pd.read_excel(citizens_path)
else:
    citizens = pd.DataFrame({
        "Citizen_ID": raw["Citizen_ID"].dropna().astype(str).drop_duplicates().reset_index(drop=True)
    })

print("=== BEFORE CLEANING ===")
print("Shape:", raw.shape)
print("Duplicates:", raw.duplicated().sum())
print("Missing values:\n", raw.isna().sum())

df = raw.copy()

# ---- 1. Duplicate removal ----
df = df.drop_duplicates()

# ---- 2. Text standardization (Borough had inconsistent casing/whitespace) ----
df["Borough"] = df["Borough"].astype(str).str.strip().str.upper()

# ---- 3. Data type correction ----
df["Created_Date"] = pd.to_datetime(df["Created_Date"], errors="coerce")
df["Closed_Date"] = pd.to_datetime(df["Closed_Date"], errors="coerce")
df["Zip_Code"] = pd.to_numeric(df["Zip_Code"], errors="coerce")

# ---- 4. Invalid value correction ----
# Closed_Date earlier than Created_Date -> invalid, set to NaT (will be flagged)
invalid_date_mask = df["Closed_Date"] < df["Created_Date"]
print("\nInvalid Closed<Created rows found:", invalid_date_mask.sum())
df.loc[invalid_date_mask, "Closed_Date"] = pd.NaT
df.loc[invalid_date_mask, "Status"] = "Open"  # can't trust closure, revert to Open

# Satisfaction_Score must be within 1-5; anything else -> NaN
invalid_sat_mask = ~df["Satisfaction_Score"].between(1, 5) & df["Satisfaction_Score"].notna()
print("Invalid Satisfaction_Score values found:", invalid_sat_mask.sum())
df.loc[invalid_sat_mask, "Satisfaction_Score"] = np.nan

# ---- 5. Missing value treatment ----
df["Priority"] = df["Priority"].fillna("Medium")             # mode imputation
df["Channel"] = df["Channel"].fillna("UNKNOWN")
df["Zip_Code"] = df["Zip_Code"].fillna(df["Zip_Code"].median()).astype(int)
# Satisfaction_Score: leave NaN for open requests (no feedback yet); that's expected/valid

# ---- 6. Outlier treatment (processing time) using IQR on closed requests ----
closed_mask = df["Status"] == "Closed"
proc_days_tmp = (df.loc[closed_mask, "Closed_Date"] - df.loc[closed_mask, "Created_Date"]).dt.total_seconds() / 86400
q1, q3 = proc_days_tmp.quantile([0.25, 0.75])
iqr = q3 - q1
upper_bound = q3 + 3 * iqr  # wide multiplier - only cap extreme data-entry errors, keep genuine long delays
extreme_idx = proc_days_tmp[proc_days_tmp > upper_bound].index
print(f"\nExtreme processing-time outliers capped: {len(extreme_idx)} (threshold {upper_bound:.1f} days)")
df.loc[extreme_idx, "Closed_Date"] = (df.loc[extreme_idx, "Created_Date"] + pd.to_timedelta(upper_bound, unit="D")).astype("datetime64[us]")

# ---- 7. Calculated fields (Day 1 transformation) ----
df["Processing_Time_Days"] = (df["Closed_Date"] - df["Created_Date"]).dt.total_seconds() / 86400
df["Processing_Time_Days"] = df["Processing_Time_Days"].round(2)

SLA_DAYS = {
    "Sanitation Dept": 2, "Water Supply Board": 3, "Roads & Transport": 5,
    "Parks & Recreation": 4, "Housing Authority": 10, "Public Health Dept": 3,
    "Electricity Board": 2, "Police / Public Safety": 1,
}
df["SLA_Target_Days"] = df["Agency"].map(SLA_DAYS)

df["Resolution_Status"] = np.select(
    [df["Status"] == "Closed", df["Status"].isin(["Open", "In Progress", "Pending"])],
    ["Resolved", "Unresolved"], default="Unknown"
)

df["Delay_Flag"] = np.where(
    (df["Resolution_Status"] == "Resolved") & (df["Processing_Time_Days"] > df["SLA_Target_Days"]),
    "Delayed", "On-Time"
)
df.loc[df["Resolution_Status"] == "Unresolved", "Delay_Flag"] = "Pending"

df["Satisfaction_Category"] = pd.cut(
    df["Satisfaction_Score"], bins=[0, 2, 3, 5], labels=["Dissatisfied", "Neutral", "Satisfied"], include_lowest=True
)

# Service Efficiency Score (0-100): combines timeliness vs SLA and satisfaction
eff = np.where(
    df["Resolution_Status"] == "Resolved",
    np.clip(100 - ((df["Processing_Time_Days"] - df["SLA_Target_Days"]) / df["SLA_Target_Days"]) * 40, 0, 100),
    np.nan
)
sat_component = df["Satisfaction_Score"].fillna(3) / 5 * 100
df["Service_Efficiency_Score"] = np.where(
    df["Resolution_Status"] == "Resolved",
    (0.6 * eff + 0.4 * sat_component).round(1),
    np.nan
)

df["Created_Year"] = df["Created_Date"].dt.year
df["Created_Month"] = df["Created_Date"].dt.month
df["Created_MonthName"] = df["Created_Date"].dt.strftime("%b-%Y")
df["Created_DayOfWeek"] = df["Created_Date"].dt.day_name()

print("\n=== AFTER CLEANING ===")
print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum())
print("\nSample calculated fields:")
print(df[["Request_ID", "Processing_Time_Days", "Resolution_Status", "Delay_Flag",
          "Satisfaction_Category", "Service_Efficiency_Score"]].head(8))

cleaned_path = data_dir / "Citizen_Service_CLEANED.xlsx"
df.to_excel(cleaned_path, index=False)
print(f"Cleaned workbook saved to: {cleaned_path}")

# ---------------------------------------------------------------------------
# STAR SCHEMA DESIGN
# ---------------------------------------------------------------------------
# Dimension: Date
dates = pd.DataFrame({"Full_Date": pd.date_range(df["Created_Date"].min().normalize(),
                                                   df["Created_Date"].max().normalize(), freq="D")})
dates["Date_ID"] = dates["Full_Date"].dt.strftime("%Y%m%d").astype(int)
dates["Year"] = dates["Full_Date"].dt.year
dates["Month"] = dates["Full_Date"].dt.month
dates["Month_Name"] = dates["Full_Date"].dt.strftime("%B")
dates["Quarter"] = dates["Full_Date"].dt.quarter
dates["Day_Of_Week"] = dates["Full_Date"].dt.day_name()
dates["Is_Weekend"] = dates["Full_Date"].dt.dayofweek >= 5
dim_date = dates[["Date_ID", "Full_Date", "Year", "Month", "Month_Name", "Quarter", "Day_Of_Week", "Is_Weekend"]]

# Dimension: Citizen
dim_citizen = citizens.copy()
dim_citizen.insert(0, "Citizen_Key", range(1, len(dim_citizen) + 1))

# Dimension: Department (Agency)
dim_department = pd.DataFrame({"Agency": list(SLA_DAYS.keys()), "SLA_Target_Days": list(SLA_DAYS.values())})
dim_department.insert(0, "Department_Key", range(1, len(dim_department) + 1))

# Dimension: Service Category (Complaint Type, linked to Agency)
service_pairs = df[["Agency", "Complaint_Type"]].drop_duplicates().reset_index(drop=True)
service_pairs.insert(0, "Service_Category_Key", range(1, len(service_pairs) + 1))
dim_service_category = service_pairs.merge(dim_department[["Agency", "Department_Key"]], on="Agency")[
    ["Service_Category_Key", "Complaint_Type", "Agency", "Department_Key"]]

# Dimension: Location
dim_location = df[["Borough", "Zip_Code", "Community_District", "Police_Precinct"]].drop_duplicates().reset_index(drop=True)
dim_location.insert(0, "Location_Key", range(1, len(dim_location) + 1))

# Dimension: Feedback (Satisfaction)
dim_feedback = pd.DataFrame({
    "Satisfaction_Score": [1, 2, 3, 4, 5],
    "Satisfaction_Category": ["Dissatisfied", "Dissatisfied", "Neutral", "Satisfied", "Satisfied"],
})
dim_feedback.insert(0, "Feedback_Key", range(1, len(dim_feedback) + 1))

# ---- Fact table ----
fact = df.copy()
fact["Date_ID"] = fact["Created_Date"].dt.strftime("%Y%m%d").astype(int)
fact = fact.merge(dim_citizen[["Citizen_ID", "Citizen_Key"]], on="Citizen_ID", how="left")
fact = fact.merge(dim_department[["Agency", "Department_Key"]], on="Agency", how="left")
fact = fact.merge(dim_service_category[["Complaint_Type", "Agency", "Service_Category_Key"]],
                   on=["Complaint_Type", "Agency"], how="left")
fact = fact.merge(dim_location[["Borough", "Zip_Code", "Community_District", "Police_Precinct", "Location_Key"]],
                   on=["Borough", "Zip_Code", "Community_District", "Police_Precinct"], how="left")
fact = fact.merge(dim_feedback[["Satisfaction_Score", "Feedback_Key"]], on="Satisfaction_Score", how="left")

fact_table = fact[[
    "Request_ID", "Date_ID", "Citizen_Key", "Department_Key", "Service_Category_Key",
    "Location_Key", "Feedback_Key", "Priority", "Channel", "Status", "Resolution_Status",
    "Delay_Flag", "Processing_Time_Days", "SLA_Target_Days", "Service_Efficiency_Score"
]].rename(columns={"Request_ID": "Request_Key"})

print("\n=== STAR SCHEMA ===")
print("Fact_Citizen_Service_Request:", fact_table.shape)
print("Dim_Date:", dim_date.shape)
print("Dim_Citizen:", dim_citizen.shape)
print("Dim_Department:", dim_department.shape)
print("Dim_Service_Category:", dim_service_category.shape)
print("Dim_Location:", dim_location.shape)
print("Dim_Feedback:", dim_feedback.shape)

star_schema_path = output_dir / "StarSchema_Tables.xlsx"
with pd.ExcelWriter(star_schema_path, engine="openpyxl") as writer:
    fact_table.to_excel(writer, sheet_name="Fact_ServiceRequest", index=False)
    dim_date.to_excel(writer, sheet_name="Dim_Date", index=False)
    dim_citizen.to_excel(writer, sheet_name="Dim_Citizen", index=False)
    dim_department.to_excel(writer, sheet_name="Dim_Department", index=False)
    dim_service_category.to_excel(writer, sheet_name="Dim_ServiceCategory", index=False)
    dim_location.to_excel(writer, sheet_name="Dim_Location", index=False)
    dim_feedback.to_excel(writer, sheet_name="Dim_Feedback", index=False)

print(f"\nStar schema workbook saved to: {star_schema_path}")
