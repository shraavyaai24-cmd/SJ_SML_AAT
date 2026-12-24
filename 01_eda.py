"""
Step 1: Data loading, cleaning and EDA
Statistical Modeling AAT - Bike-Sharing Demand Prediction

Dataset: UCI Bike Sharing (hour.csv)
Download: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
Place hour.csv in the same folder as this script.

Install: pip install pandas numpy matplotlib seaborn scipy
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------
# 1. LOAD
# ------------------------------------------------------------------
df = pd.read_csv("hour.csv", parse_dates=["dteday"])
print("Shape:", df.shape)
print(df.head())
print("\nData types:\n", df.dtypes)

# ------------------------------------------------------------------
# 2. QUALITY CHECKS
# ------------------------------------------------------------------
print("\nMissing values per column:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# Sanity check: casual + registered == cnt (this is why they leak the target)
assert (df["casual"] + df["registered"] == df["cnt"]).all()
print("Confirmed: casual + registered == cnt (exclude both from predictors)")

# The hourly file has gaps (hours with zero rentals are missing rows)
full_range = pd.date_range(df["dteday"].min(), df["dteday"].max() + pd.Timedelta(days=1), freq="h", inclusive="left")
print(f"Rows present: {len(df)} | Hours in full range: {len(full_range)} "
      f"| Missing hours: {len(full_range) - len(df)}")

# ------------------------------------------------------------------
# 3. CLEANING / FEATURE PREPARATION
# ------------------------------------------------------------------
# Convert normalised variables back to original units for interpretability
df["temp_c"] = df["temp"] * 47 - 8      # Celsius: t_min=-8,  t_max=39 (hourly scale)
df["atemp_c"] = df["atemp"] * 66 - 16   # Celsius: t_min=-16, t_max=50 (hourly scale, "feels like")
df["hum_pct"] = df["hum"] * 100         # percent
df["wind_kmh"] = df["windspeed"] * 67   # km/h

# Readable labels for categorical variables (used in plots)
df["season_lbl"] = df["season"].map({1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"})  # per UCI docs
df["weather_lbl"] = df["weathersit"].map({1: "Clear", 2: "Mist/Cloudy", 3: "Light rain/snow", 4: "Heavy rain/snow"})
df["year"] = df["yr"].map({0: 2011, 1: 2012})

# Drop identifiers and leakage columns for modelling later
model_df = df.drop(columns=["instant", "casual", "registered"])

# Log-transformed target (used later for assumption checks)
model_df["log_cnt"] = np.log1p(model_df["cnt"])

# ------------------------------------------------------------------
# 4. DESCRIPTIVE STATISTICS
# ------------------------------------------------------------------
num_cols = ["cnt", "temp_c", "atemp_c", "hum_pct", "wind_kmh"]
desc = df[num_cols].describe().T
desc["skewness"] = df[num_cols].skew()
desc["kurtosis"] = df[num_cols].kurtosis()
print("\nDescriptive statistics:\n", desc.round(3))

print("\nMean rentals by season:\n", df.groupby("season_lbl")["cnt"].agg(["mean", "median", "std"]).round(1))
print("\nMean rentals by weather:\n", df.groupby("weather_lbl")["cnt"].agg(["count", "mean", "std"]).round(1))
print("\nMean rentals by working day:\n", df.groupby("workingday")["cnt"].agg(["mean", "std"]).round(1))

# Outlier count using the IQR rule
q1, q3 = df["cnt"].quantile([0.25, 0.75])
iqr = q3 - q1
upper = q3 + 1.5 * iqr
print(f"\nIQR upper fence for cnt: {upper:.0f} | rows above: {(df['cnt'] > upper).sum()} "
      f"({(df['cnt'] > upper).mean():.1%})")
print("Note: high counts are genuine rush-hour peaks, so keep them (do not delete).")

# Normality test of the target (use a sample; Shapiro is unreliable for n > 5000)
sample = df["cnt"].sample(5000, random_state=42)
print("\nShapiro-Wilk on cnt (n=5000): stat=%.4f, p=%.3g" % stats.shapiro(sample))
sample_log = model_df["log_cnt"].sample(5000, random_state=42)
print("Shapiro-Wilk on log1p(cnt):    stat=%.4f, p=%.3g" % stats.shapiro(sample_log))

# ------------------------------------------------------------------
# 5. VISUALISATIONS
# ------------------------------------------------------------------
# 5.1 Target distribution: raw vs log
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df["cnt"], bins=50, kde=True, ax=ax[0])
ax[0].set_title(f"Distribution of cnt (skew = {df['cnt'].skew():.2f})")
sns.histplot(model_df["log_cnt"], bins=50, kde=True, ax=ax[1], color="darkorange")
ax[1].set_title(f"Distribution of log(1 + cnt) (skew = {model_df['log_cnt'].skew():.2f})")
plt.tight_layout(); plt.savefig("figures/01_target_distribution.png", dpi=150); plt.close()

# 5.2 Hourly pattern: working day vs non-working day
plt.figure(figsize=(9, 4))
sns.lineplot(data=df, x="hr", y="cnt", hue="workingday", marker="o", errorbar=None)
plt.title("Average hourly rentals: working day (1) vs non-working day (0)")
plt.xticks(range(0, 24))
plt.tight_layout(); plt.savefig("figures/02_hourly_pattern.png", dpi=150); plt.close()

# 5.3 Season and weather boxplots
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(data=df, x="season_lbl", y="cnt", order=["Winter", "Spring", "Summer", "Fall"], ax=ax[0])
ax[0].set_title("Rentals by season")
sns.boxplot(data=df, x="weather_lbl", y="cnt",
            order=["Clear", "Mist/Cloudy", "Light rain/snow", "Heavy rain/snow"], ax=ax[1])
ax[1].set_title("Rentals by weather situation"); ax[1].tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.savefig("figures/03_season_weather.png", dpi=150); plt.close()

# 5.4 Weather variables vs demand (sampled to reduce overplotting)
s = df.sample(3000, random_state=1)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, col, name in zip(ax, ["temp_c", "hum_pct", "wind_kmh"], ["Temperature (C)", "Humidity (%)", "Wind speed (km/h)"]):
    sns.regplot(data=s, x=col, y="cnt", ax=a, scatter_kws={"alpha": 0.25, "s": 10}, line_kws={"color": "red"})
    a.set_title(f"cnt vs {name}")
plt.tight_layout(); plt.savefig("figures/04_weather_scatter.png", dpi=150); plt.close()

# 5.5 Monthly trend by year (growth from 2011 to 2012)
monthly = df.groupby(["year", "mnth"])["cnt"].mean().reset_index()
plt.figure(figsize=(9, 4))
sns.lineplot(data=monthly, x="mnth", y="cnt", hue="year", marker="o", palette="Set1")
plt.title("Average hourly rentals by month"); plt.xticks(range(1, 13))
plt.tight_layout(); plt.savefig("figures/05_monthly_trend.png", dpi=150); plt.close()

# 5.6 Correlation heatmap (Pearson) of numeric variables
corr_cols = ["cnt", "temp_c", "atemp_c", "hum_pct", "wind_kmh", "hr", "mnth",
             "season", "weathersit", "workingday", "holiday", "yr"]
corr = df[corr_cols].corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlation matrix")
plt.tight_layout(); plt.savefig("figures/06_correlation_heatmap.png", dpi=150); plt.close()

print("\nCorrelation with cnt:\n", corr["cnt"].sort_values(ascending=False).round(3))
print(f"\ncorr(temp, atemp) = {df['temp'].corr(df['atemp']):.3f}  <-- near-perfect, discuss in VIF step")

# Spearman is a useful complement because hr and weather effects are non-linear
print("\nSpearman correlation with cnt:\n",
      df[corr_cols].corr(method="spearman")["cnt"].sort_values(ascending=False).round(3))

# ------------------------------------------------------------------
# 6. SAVE CLEANED DATA FOR THE NEXT STEPS
# ------------------------------------------------------------------
model_df.to_csv("bike_clean.csv", index=False)
print("\nSaved cleaned data to bike_clean.csv:", model_df.shape)
print("Figures saved in ./figures/")
