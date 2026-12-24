"""
Step 3: Phase 1 - Regression models, assumption testing, estimator validation
Statistical Modeling AAT - Bike-Sharing Demand Prediction

Input : bike_clean.csv (created by 01_eda.py)
Output: figures/ (new plots), train.csv, test.csv, coef_table.csv, results_phase1.csv

Install: pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn patsy
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrices, build_design_matrices
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.stattools import durbin_watson
from statsmodels.graphics.tsaplots import plot_acf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, TimeSeriesSplit

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------
# 0. LOAD AND SPLIT (chronological 80/20, shared by ALL later models)
# ------------------------------------------------------------------
df = pd.read_csv("bike_clean.csv", parse_dates=["dteday"])
df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)

# Only 3 rows have weathersit == 4 (heavy rain/snow); merge into category 3
df["weather3"] = df["weathersit"].clip(upper=3)

split = int(len(df) * 0.8)
train, test = df.iloc[:split].copy(), df.iloc[split:].copy()
train.to_csv("train.csv", index=False)
test.to_csv("test.csv", index=False)
print(f"Train: {len(train)} rows ({train['dteday'].min().date()} to {train['dteday'].max().date()})")
print(f"Test : {len(test)} rows ({test['dteday'].min().date()} to {test['dteday'].max().date()})")


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def metrics_orig(y_true, y_pred):
    """Metrics on the ORIGINAL rental-count scale."""
    return {"R2": r2_score(y_true, y_pred), "RMSE": rmse(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred)}


# ------------------------------------------------------------------
# 1. SIMPLE LINEAR REGRESSION: cnt ~ temp_c
# ------------------------------------------------------------------
print("\n" + "=" * 70 + "\nSIMPLE LINEAR REGRESSION\n" + "=" * 70)
slr_raw = smf.ols("cnt ~ temp_c", data=train).fit()
slr_log = smf.ols("log_cnt ~ temp_c", data=train).fit()
print(slr_raw.summary().tables[1])
print(f"Raw  : R2 = {slr_raw.rsquared:.3f}, slope = {slr_raw.params['temp_c']:.2f} rentals per +1 C")
print(f"Log  : R2 = {slr_log.rsquared:.3f}, slope = {slr_log.params['temp_c']:.4f} "
      f"(~{(np.exp(slr_log.params['temp_c']) - 1) * 100:.1f}% change in demand per +1 C)")

s = train.sample(3000, random_state=1)
xs = np.linspace(train["temp_c"].min(), train["temp_c"].max(), 100)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].scatter(s["temp_c"], s["cnt"], s=8, alpha=0.3)
ax[0].plot(xs, slr_raw.params["Intercept"] + slr_raw.params["temp_c"] * xs, "r")
ax[0].set(title=f"cnt ~ temp_c (R2 = {slr_raw.rsquared:.3f})", xlabel="Temperature (C)", ylabel="cnt")
ax[1].scatter(s["temp_c"], s["log_cnt"], s=8, alpha=0.3, color="darkorange")
ax[1].plot(xs, slr_log.params["Intercept"] + slr_log.params["temp_c"] * xs, "r")
ax[1].set(title=f"log(1+cnt) ~ temp_c (R2 = {slr_log.rsquared:.3f})", xlabel="Temperature (C)", ylabel="log(1+cnt)")
plt.tight_layout(); plt.savefig("figures/07_simple_regression.png", dpi=150); plt.close()

# ------------------------------------------------------------------
# 2. MULTIPLE LINEAR REGRESSION
# ------------------------------------------------------------------
# atemp is dropped on purpose (corr with temp ~ 0.99); mnth is dropped (redundant with season);
# holiday is dropped (workingday already captures it).
RHS = "temp_c + hum_pct + wind_kmh + C(hr) + C(season) + C(weather3) + workingday + yr"
RHS_INT = "temp_c + hum_pct + wind_kmh + C(hr) * workingday + C(season) + C(weather3) + yr"

mlr_raw = smf.ols("cnt ~ " + RHS, data=train).fit()
mlr_log = smf.ols("log_cnt ~ " + RHS, data=train).fit()
mlr_int = smf.ols("log_cnt ~ " + RHS_INT, data=train).fit()

print("\n" + "=" * 70 + "\nMULTIPLE LINEAR REGRESSION (log target)\n" + "=" * 70)
print(mlr_log.summary())

# Coefficient table with 95% CI and % effect interpretation (log model)
ci = mlr_log.conf_int()
coef_table = pd.DataFrame({
    "coef": mlr_log.params, "std_err": mlr_log.bse, "t": mlr_log.tvalues, "p_value": mlr_log.pvalues,
    "ci_low": ci[0], "ci_high": ci[1], "pct_effect": (np.exp(mlr_log.params) - 1) * 100,
})
coef_table.to_csv("coef_table.csv")
print("\nNon-hour coefficients (log model):")
print(coef_table[~coef_table.index.str.contains(r"C\(hr\)")].round(4))

print(f"\nAdj R2 | raw: {mlr_raw.rsquared_adj:.3f}  log: {mlr_log.rsquared_adj:.3f}  "
      f"log+hr:workingday interaction: {mlr_int.rsquared_adj:.3f}")
print(f"AIC (log models) | main: {mlr_log.aic:.0f}  interaction: {mlr_int.aic:.0f}  (lower is better)")

# Nested F-test: does the hr x workingday interaction significantly improve the fit?
f_stat, f_p, df_diff = mlr_int.compare_f_test(mlr_log)
print(f"Nested F-test (interaction vs main): F = {f_stat:.1f}, p = {f_p:.3g}, extra params = {int(df_diff)}")

# ------------------------------------------------------------------
# 3. ASSUMPTION TESTING
# ------------------------------------------------------------------
print("\n" + "=" * 70 + "\nREGRESSION ASSUMPTION TESTS\n" + "=" * 70)


def assumption_report(res, name, fname):
    resid, fitted = res.resid, res.fittedvalues
    std_resid = res.get_influence().resid_studentized_internal
    cooks = res.get_influence().cooks_distance[0]

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    # Linearity + homoscedasticity: residuals vs fitted
    ax[0, 0].scatter(fitted, resid, s=5, alpha=0.2)
    lw = sm.nonparametric.lowess(resid, fitted, frac=0.3, it=0)
    ax[0, 0].plot(lw[:, 0], lw[:, 1], "r"); ax[0, 0].axhline(0, color="k", lw=0.8)
    ax[0, 0].set(title="Residuals vs fitted", xlabel="Fitted", ylabel="Residual")
    # Normality: Q-Q
    sm.qqplot(resid, line="s", ax=ax[0, 1], markersize=2); ax[0, 1].set_title("Normal Q-Q")
    # Normality: histogram
    sns.histplot(resid, bins=60, kde=True, ax=ax[0, 2]); ax[0, 2].set_title("Residual distribution")
    # Homoscedasticity: scale-location
    ax[1, 0].scatter(fitted, np.sqrt(np.abs(std_resid)), s=5, alpha=0.2)
    lw2 = sm.nonparametric.lowess(np.sqrt(np.abs(std_resid)), fitted, frac=0.3, it=0)
    ax[1, 0].plot(lw2[:, 0], lw2[:, 1], "r")
    ax[1, 0].set(title="Scale-location", xlabel="Fitted", ylabel="sqrt|std resid|")
    # Independence: ACF of residuals (data is time-ordered)
    plot_acf(resid, lags=72, ax=ax[1, 1], title="Residual autocorrelation (ACF)")
    # Influence: Cook's distance
    ax[1, 1].set_xlabel("Lag (hours)")
    ax[1, 2].scatter(range(len(cooks)), cooks, s=3, alpha=0.4)
    ax[1, 2].axhline(4 / len(cooks), color="r", ls="--", label="4/n")
    ax[1, 2].set(title="Cook's distance", xlabel="Observation (time order)"); ax[1, 2].legend()
    fig.suptitle(f"Diagnostics: {name}", fontsize=14)
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()

    reset = linear_reset(res, power=2, test_type="fitted", use_f=True)
    bp = het_breuschpagan(resid, res.model.exog)
    jb = stats.jarque_bera(resid)
    sw = stats.shapiro(resid.sample(5000, random_state=1))
    return {
        "Model": name,
        "RESET F (linearity)": float(np.squeeze(reset.statistic)), "RESET p": float(np.squeeze(reset.pvalue)),
        "Shapiro W": sw[0], "Shapiro p": sw[1], "JB stat": jb[0], "JB p": jb[1],
        "Resid skew": stats.skew(resid), "Resid excess kurtosis": stats.kurtosis(resid),
        "Breusch-Pagan LM": bp[0], "BP p": bp[1],
        "Durbin-Watson": durbin_watson(resid),
        "Cook's D > 4/n": int((cooks > 4 / len(cooks)).sum()),
    }


rep = pd.DataFrame([
    assumption_report(mlr_raw, "MLR on cnt (raw)", "figures/08_diagnostics_raw.png"),
    assumption_report(mlr_log, "MLR on log(1+cnt)", "figures/09_diagnostics_log.png"),
    assumption_report(mlr_int, "MLR log + hr x workingday", "figures/10_diagnostics_interaction.png"),
]).set_index("Model").T
print(rep.round(4).to_string())
rep.to_csv("assumption_tests.csv")
print("\nHow to read: RESET/Shapiro/JB/BP p < 0.05 -> assumption violated; "
      "Durbin-Watson near 2 = no autocorrelation (values near 0 = strong positive).")

# Multicollinearity (VIF) on numeric predictors. Dummies are excluded because VIF
# for one-hot columns is not meaningful by itself.
def vif_table(frame, cols):
    X = sm.add_constant(frame[cols])
    return pd.DataFrame({"feature": cols,
                         "VIF": [variance_inflation_factor(X.values, i + 1) for i in range(len(cols))]})


print("\nVIF with BOTH temp_c and atemp_c:")
print(vif_table(train, ["temp_c", "atemp_c", "hum_pct", "wind_kmh", "workingday"]).round(2).to_string(index=False))
print("\nVIF after dropping atemp_c:")
print(vif_table(train, ["temp_c", "hum_pct", "wind_kmh", "workingday"]).round(2).to_string(index=False))
print("Rule of thumb: VIF > 5 (moderate) or > 10 (severe) indicates problematic multicollinearity.")

# ------------------------------------------------------------------
# 4. ESTIMATOR VALIDATION: cross-validation + bootstrap
# ------------------------------------------------------------------
print("\n" + "=" * 70 + "\nCROSS-VALIDATION AND BOOTSTRAP\n" + "=" * 70)
y_tr, X_tr = dmatrices("log_cnt ~ " + RHS, train, return_type="dataframe")
y_tr = y_tr.iloc[:, 0]
X_te = build_design_matrices([X_tr.design_info], test, return_type="dataframe")[0]


def cv_scores(splitter):
    rows = []
    for tr, va in splitter.split(X_tr):
        m = LinearRegression(fit_intercept=False).fit(X_tr.iloc[tr], y_tr.iloc[tr])
        p = m.predict(X_tr.iloc[va])
        y_true = np.expm1(y_tr.iloc[va])
        y_hat = np.clip(np.expm1(p), 0, None)
        rows.append({"R2_log": r2_score(y_tr.iloc[va], p), **metrics_orig(y_true, y_hat)})
    return pd.DataFrame(rows)


cv_random = cv_scores(KFold(n_splits=10, shuffle=True, random_state=42))
cv_time = cv_scores(TimeSeriesSplit(n_splits=5))
cv_summary = pd.DataFrame({
    "10-fold random (mean)": cv_random.mean(), "10-fold random (sd)": cv_random.std(),
    "TimeSeriesSplit-5 (mean)": cv_time.mean(), "TimeSeriesSplit-5 (sd)": cv_time.std(),
})
print(cv_summary.round(3).to_string())
print("Random k-fold is optimistic here because neighbouring hours are autocorrelated; "
      "the time-ordered CV is the more honest estimate.")

# Bootstrap of coefficients (case resampling, 1000 resamples) + moving-block bootstrap
KEY = ["temp_c", "hum_pct", "wind_kmh", "workingday", "yr"]
Xv, yv = X_tr.values, y_tr.values
cols = list(X_tr.columns)
n, B = len(Xv), 1000
rng = np.random.default_rng(42)


def block_indices(n, L, rng):
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, n - L + 1, nb)
    return np.concatenate([np.arange(s, s + L) for s in starts])[:n]


boot_iid = np.empty((B, len(cols)))
boot_blk = np.empty((B, len(cols)))
for b in range(B):
    i = rng.integers(0, n, n)
    boot_iid[b] = np.linalg.lstsq(Xv[i], yv[i], rcond=None)[0]
    j = block_indices(n, 168, rng)          # 168 h = one-week blocks
    boot_blk[b] = np.linalg.lstsq(Xv[j], yv[j], rcond=None)[0]

ols_ci = mlr_log.conf_int()
rows = []
for k in KEY:
    c = cols.index(k)
    rows.append({
        "coef": k, "OLS estimate": mlr_log.params[k], "OLS SE": mlr_log.bse[k],
        "Boot SE (iid)": boot_iid[:, c].std(ddof=1), "Boot SE (block)": boot_blk[:, c].std(ddof=1),
        "OLS CI": f"[{ols_ci.loc[k, 0]:.4f}, {ols_ci.loc[k, 1]:.4f}]",
        "Boot CI iid": f"[{np.percentile(boot_iid[:, c], 2.5):.4f}, {np.percentile(boot_iid[:, c], 97.5):.4f}]",
        "Boot CI block": f"[{np.percentile(boot_blk[:, c], 2.5):.4f}, {np.percentile(boot_blk[:, c], 97.5):.4f}]",
        "Boot skew": stats.skew(boot_iid[:, c]),
    })
boot_table = pd.DataFrame(rows).set_index("coef")
print(boot_table.round(5).to_string())
print("If block-bootstrap SEs are larger than OLS SEs, the OLS standard errors are too optimistic "
      "because of autocorrelated residuals.")
boot_table.to_csv("bootstrap_table.csv")

fig, ax = plt.subplots(1, len(KEY), figsize=(18, 3.5))
for a, k in zip(ax, KEY):
    c = cols.index(k)
    sns.histplot(boot_iid[:, c], bins=30, kde=True, ax=a)
    a.axvline(mlr_log.params[k], color="r", label="OLS")
    a.axvline(ols_ci.loc[k, 0], color="k", ls="--"); a.axvline(ols_ci.loc[k, 1], color="k", ls="--")
    a.set_title(k); a.set_xlabel("coefficient")
ax[0].legend()
plt.suptitle("Bootstrap distributions of coefficients (log model). Dashed = OLS 95% CI", y=1.03)
plt.tight_layout(); plt.savefig("figures/11_bootstrap_coefficients.png", dpi=150, bbox_inches="tight"); plt.close()

# ------------------------------------------------------------------
# 5. HOLD-OUT TEST PERFORMANCE (original count scale)
# ------------------------------------------------------------------
print("\n" + "=" * 70 + "\nHOLD-OUT TEST PERFORMANCE\n" + "=" * 70)
results = []
for name, res, log_target in [("MLR raw cnt", mlr_raw, False),
                              ("MLR log(1+cnt)", mlr_log, True),
                              ("MLR log + hr x workingday", mlr_int, True)]:
    pred = res.predict(test)
    if log_target:
        pred = np.expm1(pred)
    pred = np.clip(pred, 0, None)
    results.append({"Model": name, **metrics_orig(test["cnt"], pred)})
results = pd.DataFrame(results).set_index("Model")
print(results.round(3).to_string())
results.to_csv("results_phase1.csv")

print("\nDone. Files: train.csv, test.csv, coef_table.csv, assumption_tests.csv, "
      "bootstrap_table.csv, results_phase1.csv, figures/07-11")
