"""
Data analysis on two datasets:
  1. advertising_LIT.csv              (TV / Radio / Newspaper spend vs Sales)
  2. bank_transactions_dataset_LIT.xlsx (200 bank transactions)

Sections: NumPy/Pandas basics, loading & manipulation, EDA,
preprocessing, visualization (Matplotlib + Seaborn).
Run:  python analysis.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

AD_PATH = "/mnt/user-data/uploads/advertising_LIT.csv"
BANK_PATH = "/mnt/user-data/uploads/bank_transactions_dataset_LIT.xlsx"
OUT = "/mnt/user-data/outputs/plots"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.width", 140)


def hr(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def save(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}.png", dpi=130)
    plt.close()


def iqr_bounds(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    i = q3 - q1
    return q1 - k * i, q3 + k * i


# ======================================================================
# 2. DATA LOADING
# ======================================================================
hr("2. DATA LOADING")
ad = pd.read_csv(AD_PATH)
bank = pd.read_excel(BANK_PATH, sheet_name=0)
print("Advertising:", ad.shape, "| Bank:", bank.shape)
print(ad.head(), "\n")
print(bank.head())

# ======================================================================
# 1. NUMPY & PANDAS BASICS
# ======================================================================
hr("1. NUMPY & PANDAS BASICS")
tv = ad["TV"].to_numpy()
print("NumPy  TV  -> mean %.2f | median %.2f | std %.2f | min %.1f | max %.1f"
      % (np.mean(tv), np.median(tv), np.std(tv, ddof=1), tv.min(), tv.max()))
print("NumPy  percentiles (25,50,75):", np.percentile(tv, [25, 50, 75]))
print("NumPy  corr(TV, Sales): %.3f" % np.corrcoef(ad["TV"], ad["Sales"])[0, 1])
print("NumPy  total spend per row (first 5):",
      ad[["TV", "Radio", "Newspaper"]].to_numpy().sum(axis=1)[:5])
print("NumPy  Sales > mean count:", int(np.sum(ad["Sales"] > ad["Sales"].mean())))

print("\nPandas info (Advertising):")
ad.info()
print("\nPandas info (Bank):")
bank.info()
print("\nDtypes:\n", bank.dtypes)
print("\nBank Debit/Credit/Balance as NumPy ->",
      "total debit %.2f | total credit %.2f" % (np.sum(bank["Debit"]), np.sum(bank["Credit"])))

# ======================================================================
# 2. DATA MANIPULATION
# ======================================================================
hr("2. DATA MANIPULATION")
# --- Advertising
ad["Total_Spend"] = ad[["TV", "Radio", "Newspaper"]].sum(axis=1)
ad["Sales_per_Spend"] = ad["Sales"] / ad["Total_Spend"]
ad["TV_Level"] = pd.qcut(ad["TV"], 3, labels=["Low", "Medium", "High"])
print(ad.sort_values("Sales", ascending=False).head(5))
print("\nAvg Sales by TV spend level:\n", ad.groupby("TV_Level", observed=True)["Sales"].agg(["mean", "count"]).round(2))
print("\nRows with TV > 200 and Radio > 30:", len(ad.query("TV > 200 and Radio > 30")))

# --- Bank
bank["Date"] = pd.to_datetime(bank["Date"])
bank["Month"] = bank["Date"].dt.to_period("M").astype(str)
bank["Weekday"] = bank["Date"].dt.day_name()
bank["Amount"] = bank["Credit"] - bank["Debit"]          # net effect on balance
bank["Type"] = np.where(bank["Credit"] > 0, "Credit", "Debit")
print(bank.head())
print("\nTransactions by Description & Type:\n",
      bank.groupby(["Description", "Type"]).agg(count=("Amount", "size"),
                                                  total=("Amount", "sum")).round(2))
monthly = bank.groupby("Month").agg(Debit=("Debit", "sum"), Credit=("Credit", "sum"),
                                    Txns=("Transaction ID", "count")).round(2)
monthly["Net"] = monthly["Credit"] - monthly["Debit"]
print("\nMonthly summary:\n", monthly)
print("\nPivot (Month x Type, total amount):\n",
      bank.pivot_table(index="Month", columns="Type", values="Amount",
                       aggfunc="sum").round(2))

# ======================================================================
# 3. EDA
# ======================================================================
hr("3. EDA - ADVERTISING")
print(ad[["TV", "Radio", "Newspaper", "Sales"]].describe().round(2))
print("\nSkewness:\n", ad[["TV", "Radio", "Newspaper", "Sales"]].skew().round(3))
print("\nCorrelation matrix:\n", ad[["TV", "Radio", "Newspaper", "Sales"]].corr().round(3))

hr("3. EDA - BANK")
print(bank[["Debit", "Credit", "Balance"]].describe().round(2))
print("\nDescription counts:\n", bank["Description"].value_counts())
print("\nDate range:", bank["Date"].min().date(), "->", bank["Date"].max().date())
print("Transaction ID unique:", bank["Transaction ID"].is_unique)
print("Rows with both debit & credit > 0:", int(((bank.Debit > 0) & (bank.Credit > 0)).sum()))
print("Rows with neither:", int(((bank.Debit == 0) & (bank.Credit == 0)).sum()))
# Balance integrity: Balance[i] should equal Balance[i-1] + Credit[i] - Debit[i]
by_id = bank.sort_values("Transaction ID").reset_index(drop=True)
expected = by_id["Balance"].shift(1) + by_id["Credit"] - by_id["Debit"]
mismatch = (~np.isclose(expected.iloc[1:], by_id["Balance"].iloc[1:], atol=0.01)).sum()
print("Running-balance mismatches (in Transaction ID order):", int(mismatch))
print("Dates in ID order are chronological:", by_id["Date"].is_monotonic_increasing)

# ======================================================================
# 4. PREPROCESSING
# ======================================================================
hr("4. PREPROCESSING")
for name, df in [("Advertising", ad[["TV", "Radio", "Newspaper", "Sales"]]), ("Bank", bank)]:
    print(f"{name}: missing = {int(df.isna().sum().sum())}, duplicate rows = {int(df.duplicated().sum())}")

# Handling missing / duplicates (defensive - neither dataset has any)
ad_clean = ad[["TV", "Radio", "Newspaper", "Sales"]].drop_duplicates().copy()
ad_clean = ad_clean.fillna(ad_clean.median(numeric_only=True))
bank_clean = bank.drop_duplicates(subset="Transaction ID").copy()
bank_clean[["Debit", "Credit", "Balance"]] = bank_clean[["Debit", "Credit", "Balance"]].fillna(0)
bank_clean["Description"] = bank_clean["Description"].str.strip().str.title()

# Outlier detection (IQR rule)
print("\nIQR outlier counts:")
for col in ["TV", "Radio", "Newspaper", "Sales"]:
    lo, hi = iqr_bounds(ad_clean[col])
    n = int(((ad_clean[col] < lo) | (ad_clean[col] > hi)).sum())
    print(f"  Advertising.{col:<10} bounds [{lo:8.2f}, {hi:8.2f}] -> {n}")
for col in ["Debit", "Credit", "Balance"]:
    nz = bank_clean.loc[bank_clean[col] > 0, col]       # ignore structural zeros
    lo, hi = iqr_bounds(nz)
    n = int(((nz < lo) | (nz > hi)).sum())
    print(f"  Bank.{col:<17} bounds [{lo:8.2f}, {hi:8.2f}] -> {n} (non-zero values only)")

# Treatment: Newspaper has outliers -> cap (winsorize) at IQR bounds; keeps all rows
lo, hi = iqr_bounds(ad_clean["Newspaper"])
print("\nNewspaper values above upper bound:\n", ad_clean.loc[ad_clean["Newspaper"] > hi, "Newspaper"].tolist())
ad_clean["Newspaper_capped"] = ad_clean["Newspaper"].clip(lo, hi)

# Transformation / scaling
feat = ["TV", "Radio", "Newspaper_capped"]
ad_scaled = (ad_clean[feat] - ad_clean[feat].mean()) / ad_clean[feat].std()      # z-score
ad_minmax = (ad_clean[feat] - ad_clean[feat].min()) / (ad_clean[feat].max() - ad_clean[feat].min())
print("\nZ-score means (~0):", ad_scaled.mean().round(6).to_dict())
print("Min-max range:", ad_minmax.min().tolist(), ad_minmax.max().tolist())

# Encoding (bank)
bank_encoded = pd.get_dummies(bank_clean, columns=["Description"], prefix="Desc", dtype=int)
print("\nBank encoded shape:", bank_encoded.shape)

# Save cleaned files
ad_clean.to_csv("/mnt/user-data/outputs/advertising_clean.csv", index=False)
bank_clean.sort_values("Date").to_csv("/mnt/user-data/outputs/bank_transactions_clean.csv", index=False)
print("Saved cleaned CSVs.")

# ======================================================================
# 5. VISUALIZATION
# ======================================================================
hr("5. VISUALIZATION")

# ---- Advertising
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for a, c in zip(ax.ravel(), ["TV", "Radio", "Newspaper", "Sales"]):
    sns.histplot(ad_clean[c], kde=True, ax=a)
    a.set_title(f"Distribution of {c}")
fig.suptitle("Advertising - Distributions", fontsize=14)
save("ad_01_distributions")

fig, ax = plt.subplots(1, 4, figsize=(14, 4))
for a, c in zip(ax, ["TV", "Radio", "Newspaper", "Sales"]):
    sns.boxplot(y=ad_clean[c], ax=a)
    a.set_title(c)
fig.suptitle("Advertising - Boxplots (outlier check)", fontsize=14)
save("ad_02_boxplots")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for a, c in zip(ax, ["TV", "Radio", "Newspaper"]):
    sns.regplot(x=ad_clean[c], y=ad_clean["Sales"], ax=a,
                scatter_kws={"alpha": 0.6}, line_kws={"color": "red"})
    r = ad_clean[c].corr(ad_clean["Sales"])
    a.set_title(f"{c} vs Sales (r = {r:.2f})")
save("ad_03_scatter_vs_sales")

plt.figure(figsize=(6.5, 5))
sns.heatmap(ad_clean[["TV", "Radio", "Newspaper", "Sales"]].corr(),
            annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("Advertising - Correlation Heatmap")
save("ad_04_correlation_heatmap")

g = sns.pairplot(ad_clean[["TV", "Radio", "Newspaper", "Sales"]], diag_kind="kde",
                 plot_kws={"alpha": 0.6})
g.figure.suptitle("Advertising - Pairplot", y=1.02)
g.figure.savefig(f"{OUT}/ad_05_pairplot.png", dpi=110, bbox_inches="tight")
plt.close("all")

plt.figure(figsize=(6, 4.5))
sns.barplot(data=ad, x="TV_Level", y="Sales", order=["Low", "Medium", "High"], errorbar="sd")
plt.title("Average Sales by TV Spend Level")
save("ad_06_sales_by_tv_level")

# ---- Bank
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
cnt = bank_clean["Description"].value_counts()
sns.barplot(x=cnt.values, y=cnt.index, ax=ax[0])
ax[0].set_title("Transactions by Description"); ax[0].set_xlabel("Count")
tot = bank_clean.groupby("Description")["Amount"].sum().sort_values()
sns.barplot(x=tot.values, y=tot.index, ax=ax[1],
            palette=["#c0392b" if v < 0 else "#27ae60" for v in tot.values], hue=tot.index, legend=False)
ax[1].set_title("Net Amount by Description (Credit - Debit)"); ax[1].set_xlabel("Amount")
save("bank_01_description")

plt.figure(figsize=(10, 4.5))
ts = bank_clean.sort_values("Date")
plt.plot(ts["Date"], ts["Balance"], marker=".", lw=1)
plt.title("Balance over Time (Date order)"); plt.xlabel("Date"); plt.ylabel("Balance")
save("bank_02_balance_time")

plt.figure(figsize=(10, 4.5))
ids = bank_clean.sort_values("Transaction ID")
plt.plot(range(len(ids)), ids["Balance"], lw=1.2)
plt.title("Running Balance (Transaction ID order)"); plt.xlabel("Transaction sequence"); plt.ylabel("Balance")
save("bank_03_balance_sequence")

m = bank_clean.groupby("Month")[["Debit", "Credit"]].sum()
m.plot(kind="bar", figsize=(9, 4.5), color=["#c0392b", "#27ae60"], rot=0)
plt.title("Monthly Debit vs Credit"); plt.ylabel("Amount")
save("bank_04_monthly_debit_credit")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, c, col in zip(ax, ["Debit", "Credit", "Balance"], ["#c0392b", "#27ae60", "#2980b9"]):
    sns.histplot(bank_clean.loc[bank_clean[c] > 0, c] if c != "Balance" else bank_clean[c],
                 kde=True, ax=a, color=col)
    a.set_title(f"{c} distribution" + (" (non-zero)" if c != "Balance" else ""))
save("bank_05_distributions")

plt.figure(figsize=(11, 5))
sns.boxplot(data=bank_clean, x="Description", y="Amount")
plt.xticks(rotation=40, ha="right"); plt.axhline(0, color="k", lw=.8)
plt.title("Transaction Amount by Description (negative = debit)")
save("bank_06_amount_boxplot")

plt.figure(figsize=(6, 5))
sns.heatmap(bank_clean[["Debit", "Credit", "Balance", "Amount"]].corr(),
            annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("Bank - Correlation Heatmap")
save("bank_07_correlation_heatmap")

plt.figure(figsize=(7, 4))
bank_clean["Weekday"] = pd.Categorical(bank_clean["Weekday"],
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], ordered=True)
sns.countplot(data=bank_clean, x="Weekday", hue="Type", palette=["#27ae60", "#c0392b"])
plt.xticks(rotation=30); plt.title("Transactions by Weekday")
save("bank_08_weekday")

print("Saved plots to", OUT)
print(sorted(os.listdir(OUT)))
