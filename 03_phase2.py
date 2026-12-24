"""
Step 4: Phase 2 - Feature selection, regularization, ML models, comparative evaluation
Statistical Modeling AAT - Bike-Sharing Demand Prediction

Input : train.csv, test.csv (created by 02_regression.py; do NOT re-split)
Output: figures/12-18, all_results.csv, feature_selection_summary.csv, test_predictions.csv

Run time: a few minutes (hyper-parameter search). For a quick trial run:
    Windows (cmd):  set QUICK=1 && python 03_phase2.py
    Mac/Linux    :  QUICK=1 python 03_phase2.py

Install: pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.linear_model import Ridge, Lasso, LinearRegression, lasso_path
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid")
RNG_SEED = 42
QUICK = os.environ.get("QUICK") == "1"
ML_TARGET = "raw"          # "raw" = fit trees on cnt, "log" = fit trees on log(1+cnt)

train = pd.read_csv("train.csv", parse_dates=["dteday"])
test = pd.read_csv("test.csv", parse_dates=["dteday"])
ntr = len(train)
print(f"Train {len(train)} rows | Test {len(test)} rows | QUICK mode: {QUICK}")


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def metrics_orig(y_true, y_pred):
    return {"R2": r2_score(y_true, y_pred), "RMSE": rmse(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred)}


def back(pred, is_log):
    """Return predictions on the original count scale, never negative."""
    return np.clip(np.expm1(pred) if is_log else pred, 0, None)


# ------------------------------------------------------------------
# DESIGN MATRICES for linear / regularised models
# ------------------------------------------------------------------
NUM = ["temp_c", "atemp_c", "hum_pct", "wind_kmh"]
BIN = ["workingday", "holiday", "yr"]
CAT = ["hr", "season", "weather3", "weekday"]
GROUPS = NUM + BIN + CAT
full = pd.concat([train, test], ignore_index=True)


def make_design(interaction=False, drop_first=False):
    X = full[NUM + BIN].astype(float).copy()
    D = pd.get_dummies(full[CAT], columns=CAT, drop_first=drop_first, dtype=float)
    X = pd.concat([X, D], axis=1)
    if interaction:   # hour x workingday interaction (the main non-linearity in this data)
        for c in [c for c in D.columns if c.startswith("hr_")]:
            X[c + "_x_wd"] = D[c] * full["workingday"].values
    return X.iloc[:ntr], X.iloc[ntr:]


def group_of(col):
    if "_x_wd" in col:
        return "hr x workingday"
    if col in NUM + BIN:
        return col
    return col.rsplit("_", 1)[0]


y_log_tr = train["log_cnt"].values
ts_cv = TimeSeriesSplit(n_splits=5)


def fit_regularised(kind, X_tr):
    if kind == "ridge":
        model, grid = Ridge(), np.logspace(-2, 4, 30)
    else:
        model, grid = Lasso(max_iter=50000), np.logspace(-4, 0, 25)
    pipe = Pipeline([("sc", StandardScaler()), ("m", model)])
    gs = GridSearchCV(pipe, {"m__alpha": grid}, cv=ts_cv,
                      scoring="neg_root_mean_squared_error", n_jobs=-1)
    return gs.fit(X_tr, y_log_tr)


# ==================================================================
# 1. FEATURE SELECTION
# ==================================================================
print("\n" + "=" * 70 + "\n1. FEATURE SELECTION\n" + "=" * 70)

# 1a. Filter method: correlation (numeric) / correlation ratio eta (categorical)
def eta(cat, y):
    ss_b = sum(len(g) * (g.mean() - y.mean()) ** 2 for _, g in y.groupby(cat))
    return float(np.sqrt(ss_b / ((y - y.mean()) ** 2).sum()))


rel = {}
for g in NUM + BIN:
    rel[g] = abs(train[g].corr(train["log_cnt"]))
for g in CAT:
    rel[g] = eta(train[g], train["log_cnt"])
rel = pd.Series(rel).sort_values(ascending=False)
print("Association with log(1+cnt) (|Pearson r| for numeric/binary, eta for categorical):")
print(rel.round(3).to_string())

filter_sel = set(rel[rel >= 0.10].index)
if abs(train["temp_c"].corr(train["atemp_c"])) > 0.9:       # redundancy pruning
    drop = "atemp_c" if rel["atemp_c"] <= rel["temp_c"] else "temp_c"
    filter_sel.discard(drop)
    print(f"Redundancy: temp_c and atemp_c correlate at "
          f"{train['temp_c'].corr(train['atemp_c']):.3f}; dropping {drop}")

# 1b. Wrapper method: forward stepwise selection by AIC (at the variable-group level)
TERMS = {"temp_c": "temp_c", "atemp_c": "atemp_c", "hum_pct": "hum_pct", "wind_kmh": "wind_kmh",
         "hr": "C(hr)", "season": "C(season)", "weather3": "C(weather3)", "workingday": "workingday",
         "holiday": "holiday", "weekday": "C(weekday)", "yr": "yr"}


def forward_aic(data, response, terms):
    selected, remaining = [], list(terms)
    best = smf.ols(f"{response} ~ 1", data).fit().aic
    steps = []
    while remaining:
        scored = [(smf.ols(f"{response} ~ " + " + ".join(terms[s] for s in selected + [t]), data).fit().aic, t)
                  for t in remaining]
        aic, t = min(scored)
        if aic >= best - 1e-6:
            break
        selected.append(t); remaining.remove(t); best = aic
        steps.append((t, aic))
    return selected, steps


step_sel, steps = forward_aic(train, "log_cnt", TERMS)
print("\nForward stepwise (AIC) order of entry:")
for t, a in steps:
    print(f"  + {t:<11s} AIC = {a:,.0f}")

# 1c. Embedded method: LASSO (base design, no interaction)
Xb_tr, Xb_te = make_design(interaction=False)
lasso_base = fit_regularised("lasso", Xb_tr)
lcoef = lasso_base.best_estimator_.named_steps["m"].coef_
lasso_sel = {group_of(c) for c, v in zip(Xb_tr.columns, lcoef) if abs(v) > 1e-8}
print(f"\nLASSO (alpha = {lasso_base.best_params_['m__alpha']:.5f}) keeps groups: {sorted(lasso_sel)}")

# 1d. Tree-based: permutation importance of a Random Forest on a validation slice of the TRAIN set
ML_FEATS = ["hr", "season", "weather3", "weekday", "workingday", "holiday", "yr",
            "temp_c", "hum_pct", "wind_kmh"]
cut = int(ntr * 0.8)
rf_probe = RandomForestRegressor(n_estimators=100 if QUICK else 250, min_samples_leaf=3,
                                 n_jobs=-1, random_state=RNG_SEED)
rf_probe.fit(train[ML_FEATS].iloc[:cut], train["cnt"].iloc[:cut])
perm = permutation_importance(rf_probe, train[ML_FEATS].iloc[cut:], train["cnt"].iloc[cut:],
                              n_repeats=5, random_state=RNG_SEED, scoring="neg_root_mean_squared_error")
imp = pd.Series(perm.importances_mean, index=ML_FEATS).clip(lower=0)
imp_share = (imp / imp.sum()).sort_values(ascending=False)
print("\nRandom Forest permutation importance (share of total, validation slice):")
print(imp_share.round(3).to_string())
rf_sel = set(imp_share[imp_share >= 0.02].index)

plt.figure(figsize=(7, 4))
imp_share.sort_values().plot.barh(color="steelblue")
plt.title("Random Forest permutation importance (validation slice)"); plt.xlabel("Share of total importance")
plt.tight_layout(); plt.savefig("figures/12_rf_importance.png", dpi=150); plt.close()

# 1e. Agreement table
sel = pd.DataFrame({
    "Correlation filter": [g in filter_sel for g in GROUPS],
    "Stepwise AIC": [g in step_sel for g in GROUPS],
    "LASSO": [g in lasso_sel for g in GROUPS],
    "RF importance": [("n/a" if g not in ML_FEATS else g in rf_sel) for g in GROUPS],
}, index=GROUPS)
sel["Votes"] = sel.apply(lambda r: sum(v is True for v in r), axis=1)
print("\nFeature-selection agreement (True = kept):")
print(sel.to_string())
sel.to_csv("feature_selection_summary.csv")

# ==================================================================
# 2. REGULARIZATION (Ridge / LASSO), time-ordered CV to choose alpha
# ==================================================================
print("\n" + "=" * 70 + "\n2. REGULARIZATION\n" + "=" * 70)
Xi_tr, Xi_te = make_design(interaction=True)
ridge_base = fit_regularised("ridge", Xb_tr)
ridge_int = fit_regularised("ridge", Xi_tr)
lasso_int = fit_regularised("lasso", Xi_tr)
for nm, m in [("Ridge (base)", ridge_base), ("Ridge (+hr x workingday)", ridge_int),
              ("LASSO (base)", lasso_base), ("LASSO (+hr x workingday)", lasso_int)]:
    print(f"{nm:<26s} alpha = {m.best_params_['m__alpha']:.5f} | CV RMSE (log scale) = {-m.best_score_:.4f}")

# Multicollinearity demo: temp_c vs atemp_c under OLS, Ridge and LASSO (standardised units)
Xo_tr, _ = make_design(interaction=False, drop_first=True)
sc = StandardScaler().fit(Xo_tr)
ols_std = LinearRegression().fit(sc.transform(Xo_tr), y_log_tr)
cmp_cols = ["temp_c", "atemp_c", "hum_pct", "wind_kmh"]
tab = pd.DataFrame({
    "OLS": [ols_std.coef_[list(Xo_tr.columns).index(c)] for c in cmp_cols],
    "Ridge": [ridge_base.best_estimator_.named_steps["m"].coef_[list(Xb_tr.columns).index(c)] for c in cmp_cols],
    "LASSO": [lcoef[list(Xb_tr.columns).index(c)] for c in cmp_cols],
}, index=cmp_cols)
print("\nStandardised coefficients (effect of +1 SD on log demand):")
print(tab.round(4).to_string())
print("Compare temp_c vs atemp_c across the three columns: with near-duplicate predictors, OLS can split or "
      "inflate their effects, Ridge tends to share the weight, LASSO tends to keep one and shrink the other.")

# LASSO coefficient path (base design)
Xs = StandardScaler().fit_transform(Xb_tr)
alphas, coefs, _ = lasso_path(Xs, y_log_tr - y_log_tr.mean(), alphas=np.logspace(-4, 0, 60))
plt.figure(figsize=(9, 5))
for j, c in enumerate(Xb_tr.columns):
    if c in NUM + BIN:
        plt.plot(alphas, coefs[j], lw=2, label=c)
    else:
        plt.plot(alphas, coefs[j], lw=0.7, color="lightgray")
plt.axvline(lasso_base.best_params_["m__alpha"], color="k", ls="--", label="chosen alpha")
plt.xscale("log"); plt.xlabel("alpha (log scale)"); plt.ylabel("standardised coefficient")
plt.title("LASSO coefficient paths (grey = one-hot dummies)"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/13_lasso_path.png", dpi=150); plt.close()

# ==================================================================
# 3. MACHINE LEARNING MODELS (Random Forest, Gradient Boosting)
# ==================================================================
print("\n" + "=" * 70 + f"\n3. ML MODELS (fitted on {ML_TARGET} target)\n" + "=" * 70)
ml_log = ML_TARGET == "log"
y_ml = train["log_cnt"] if ml_log else train["cnt"]
Xm_tr, Xm_te = train[ML_FEATS], test[ML_FEATS]
ml_cv = TimeSeriesSplit(n_splits=3)
n_iter = 4 if QUICK else 12

rf_space = {"n_estimators": [100] if QUICK else [200, 400], "max_depth": [10, 20, None],
            "min_samples_leaf": [1, 3, 5], "max_features": [0.5, 0.8, 1.0]}
gb_space = {"n_estimators": [100, 200] if QUICK else [200, 400, 600], "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [3, 4, 5], "subsample": [0.7, 1.0], "min_samples_leaf": [1, 5, 10]}

t0 = time.time()
rf_search = RandomizedSearchCV(RandomForestRegressor(random_state=RNG_SEED, n_jobs=-1), rf_space,
                               n_iter=n_iter, cv=ml_cv, scoring="neg_root_mean_squared_error",
                               random_state=RNG_SEED, n_jobs=1).fit(Xm_tr, y_ml)
print(f"Random Forest best params: {rf_search.best_params_} ({time.time() - t0:.0f}s)")
t0 = time.time()
gb_search = RandomizedSearchCV(GradientBoostingRegressor(random_state=RNG_SEED), gb_space,
                               n_iter=n_iter, cv=ml_cv, scoring="neg_root_mean_squared_error",
                               random_state=RNG_SEED, n_jobs=-1).fit(Xm_tr, y_ml)
print(f"Gradient Boosting best params: {gb_search.best_params_} ({time.time() - t0:.0f}s)")
rf, gb = rf_search.best_estimator_, gb_search.best_estimator_

# ==================================================================
# 4. EVALUATION OF ALL MODELS ON THE SAME HOLD-OUT TEST SET
# ==================================================================
print("\n" + "=" * 70 + "\n4. MODEL EVALUATION AND COMPARISON\n" + "=" * 70)
RHS = "temp_c + hum_pct + wind_kmh + C(hr) + C(season) + C(weather3) + workingday + yr"
RHS_INT = "temp_c + hum_pct + wind_kmh + C(hr) * workingday + C(season) + C(weather3) + yr"
ols_raw = smf.ols("cnt ~ " + RHS, train).fit()
ols_log = smf.ols("log_cnt ~ " + RHS, train).fit()
ols_int = smf.ols("log_cnt ~ " + RHS_INT, train).fit()

models = [  # name, family, train_pred, test_pred, n_params
    ("OLS (raw cnt)", "Statistical", back(ols_raw.predict(train), False), back(ols_raw.predict(test), False), len(ols_raw.params)),
    ("OLS (log cnt)", "Statistical", back(ols_log.predict(train), True), back(ols_log.predict(test), True), len(ols_log.params)),
    ("OLS (log, hr x workingday)", "Statistical", back(ols_int.predict(train), True), back(ols_int.predict(test), True), len(ols_int.params)),
    ("Ridge (log, +interaction)", "Statistical", back(ridge_int.predict(Xi_tr), True), back(ridge_int.predict(Xi_te), True), Xi_tr.shape[1] + 1),
    ("LASSO (log, +interaction)", "Statistical",  back(lasso_int.predict(Xi_tr), True), back(lasso_int.predict(Xi_te), True),
     int((np.abs(lasso_int.best_estimator_.named_steps['m'].coef_) > 1e-8).sum()) + 1),
    ("Random Forest", "ML", back(rf.predict(Xm_tr), ml_log), back(rf.predict(Xm_te), ml_log), np.nan),
    ("Gradient Boosting", "ML", back(gb.predict(Xm_tr), ml_log), back(gb.predict(Xm_te), ml_log), np.nan),
]
y_te = test["cnt"].values
rows, preds = [], {}
for name, fam, ptr, pte, k in models:
    mt, ms = metrics_orig(train["cnt"], ptr), metrics_orig(y_te, pte)
    rows.append({"Model": name, "Family": fam, "Params": k, "Train R2": mt["R2"], "Test R2": ms["R2"],
                 "Test RMSE": ms["RMSE"], "Test MAE": ms["MAE"], "Overfit gap (R2)": mt["R2"] - ms["R2"]})
    preds[name] = pte
res = pd.DataFrame(rows).set_index("Model")
print(res.round(3).to_string())
res.to_csv("all_results.csv")
pd.DataFrame({"actual": y_te, **preds}, index=test["dteday"] + pd.to_timedelta(test["hr"], unit="h")).to_csv("test_predictions.csv")

# Block-bootstrap confidence intervals for test RMSE (accounts for autocorrelation)
rng = np.random.default_rng(RNG_SEED)
nte, L, B = len(y_te), 168, 1000
blocks = []
for _ in range(B):
    nb = int(np.ceil(nte / L)); starts = rng.integers(0, nte - L + 1, nb)
    blocks.append(np.concatenate([np.arange(s, s + L) for s in starts])[:nte])
boot_rmse = {m: np.array([rmse(y_te[i], p[i]) for i in blocks]) for m, p in preds.items()}
ci_tab = pd.DataFrame({m: {"RMSE": rmse(y_te, preds[m]), "CI low": np.percentile(v, 2.5), "CI high": np.percentile(v, 97.5)}
                       for m, v in boot_rmse.items()}).T
print("\nTest RMSE with 95% block-bootstrap CI:")
print(ci_tab.round(2).to_string())

best = res["Test RMSE"].idxmin()
second = res["Test RMSE"].drop(best).idxmin()
diff = boot_rmse[second] - boot_rmse[best]
print(f"\nBest by RMSE: {best} | runner-up: {second}")
print(f"RMSE({second}) - RMSE({best}): mean {diff.mean():.2f}, 95% CI [{np.percentile(diff, 2.5):.2f}, {np.percentile(diff, 97.5):.2f}]"
      f" -> {'clear difference' if np.percentile(diff, 2.5) > 0 else 'difference NOT clearly significant'}")
if abs(diff.mean()) < 0.01 * res.loc[best, "Test RMSE"]:
    print("   (but the gap is under 1% of RMSE, so the two are practically equivalent: prefer the simpler one)")
best_stat = res[res["Family"] == "Statistical"]["Test RMSE"].idxmin()
best_ml = res[res["Family"] == "ML"]["Test RMSE"].idxmin()
print(f"Best statistical model: {best_stat} (RMSE {res.loc[best_stat, 'Test RMSE']:.2f}, R2 {res.loc[best_stat, 'Test R2']:.3f})")
print(f"Best ML model         : {best_ml} (RMSE {res.loc[best_ml, 'Test RMSE']:.2f}, R2 {res.loc[best_ml, 'Test R2']:.3f})")
d2 = boot_rmse[best_ml] - boot_rmse[best_stat]
print(f"RMSE(ML) - RMSE(statistical): mean {d2.mean():.2f}, 95% CI [{np.percentile(d2, 2.5):.2f}, {np.percentile(d2, 97.5):.2f}]"
      f" -> {'ML is worse' if np.percentile(d2, 2.5) > 0 else 'ML is better' if np.percentile(d2, 97.5) < 0 else 'no clear winner'}")

# ---------------- Figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
colors = ["#4c72b0" if f == "Statistical" else "#dd8452" for f in res["Family"]]
ax[0].barh(res.index, res["Test RMSE"], color=colors); ax[0].set_title("Test RMSE (lower is better)"); ax[0].invert_yaxis()
ax[1].barh(res.index, res["Test R2"], color=colors); ax[1].set_title("Test R2 (higher is better)"); ax[1].invert_yaxis()
ax[1].set_yticklabels([])
plt.suptitle("Blue = statistical, orange = machine learning")
plt.tight_layout(); plt.savefig("figures/14_model_comparison.png", dpi=150); plt.close()

fig, axes = plt.subplots(2, 4, figsize=(18, 8)); axes = axes.ravel()
mx = np.percentile(y_te, 99.5)
for a, (m, p) in zip(axes, preds.items()):
    a.scatter(y_te, p, s=4, alpha=0.3); a.plot([0, mx], [0, mx], "r--")
    a.set(title=f"{m}\nRMSE {rmse(y_te, p):.1f}", xlabel="Actual", ylabel="Predicted", xlim=(0, mx), ylim=(0, mx))
axes[-1].axis("off")
plt.tight_layout(); plt.savefig("figures/15_actual_vs_predicted.png", dpi=150); plt.close()

# Average hourly profile on working days: actual vs predicted
tmp = test[["hr", "workingday"]].copy(); tmp["actual"] = y_te
for m, p in preds.items():
    tmp[m] = p
prof = tmp[tmp["workingday"] == 1].groupby("hr").mean(numeric_only=True)
plt.figure(figsize=(11, 5))
plt.plot(prof.index, prof["actual"], "k-", lw=3, label="Actual")
for m in ["OLS (log cnt)", "OLS (log, hr x workingday)", "Random Forest", "Gradient Boosting"]:
    plt.plot(prof.index, prof[m], lw=1.8, label=m)
plt.xticks(range(24)); plt.xlabel("Hour of day"); plt.ylabel("Mean rentals")
plt.title("Working days (test period): actual vs predicted hourly profile"); plt.legend()
plt.tight_layout(); plt.savefig("figures/16_hourly_profile.png", dpi=150); plt.close()

# Two weeks of the test period
ts = pd.DataFrame({"actual": y_te, **preds}, index=test["dteday"] + pd.to_timedelta(test["hr"], unit="h")).iloc[:336]
plt.figure(figsize=(14, 4.5))
plt.plot(ts.index, ts["actual"], "k", lw=1.8, label="Actual")
for m in ["OLS (log, hr x workingday)", best]:
    plt.plot(ts.index, ts[m], lw=1.2, label=m)
plt.title("First 14 days of the test period"); plt.legend(); plt.ylabel("Rentals per hour")
plt.tight_layout(); plt.savefig("figures/17_timeseries_test.png", dpi=150); plt.close()

# Interpretation of the Gradient Boosting model: partial dependence
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
PartialDependenceDisplay.from_estimator(gb, Xm_tr.sample(3000, random_state=1).astype(float),
                                        ["hr", "temp_c", "hum_pct"], ax=ax)
plt.suptitle("Gradient Boosting: partial dependence (effect on predicted rentals)")
plt.tight_layout(); plt.savefig("figures/18_partial_dependence.png", dpi=150); plt.close()

# ---------------- Save models for the dashboard (app.py) ----------------
import json
import joblib
os.makedirs("models", exist_ok=True)
ols_int.remove_data()
ols_int.save("models/ols_int.pkl")
joblib.dump(rf, "models/rf.joblib", compress=3)   # compressed: a Random Forest can be 100+ MB otherwise
joblib.dump(gb, "models/gb.joblib", compress=3)
for f in os.listdir("models"):
    print(f"  models/{f}: {os.path.getsize(os.path.join('models', f)) / 1e6:.1f} MB")
with open("models/meta.json", "w") as fh:
    json.dump({"ml_feats": ML_FEATS, "ml_log": ml_log, "best_model": best, "best_statistical": best_stat,
               "best_ml": best_ml}, fh)
print("Saved models/ols_int.pkl, rf.joblib, gb.joblib, meta.json")

print("\nDone. Files: all_results.csv, feature_selection_summary.csv, test_predictions.csv, figures/12-18, models/")
