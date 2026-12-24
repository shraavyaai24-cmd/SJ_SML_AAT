"""
Interactive dashboard: Bike-Sharing Demand Prediction (Statistical Modeling AAT)

Run:  streamlit run app.py
Needs (in the same folder): train.csv, test.csv, all_results.csv, test_predictions.csv,
feature_selection_summary.csv, coef_table.csv, assumption_tests.csv, bootstrap_table.csv, models/
(all produced by 01_eda.py, 02_regression.py and 03_phase2.py).

Optional password: set the APP_PASSWORD environment variable (or a Streamlit secret).
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st

st.set_page_config(page_title="Bike-Sharing Demand", page_icon="🚲", layout="wide")
ROOT = Path(__file__).parent

SEASONS = {"Winter": 1, "Spring": 2, "Summer": 3, "Fall": 4}
WEATHER = {"Clear": 1, "Mist / cloudy": 2, "Light rain / snow": 3}


# ------------------------------------------------------------------
# Access control (simple shared password)
# ------------------------------------------------------------------
def check_password() -> bool:
    pw = os.environ.get("APP_PASSWORD")
    if pw is None:
        try:
            pw = st.secrets.get("APP_PASSWORD")
        except Exception:
            pw = None
    if not pw:
        return True                      # no password configured -> open (fine on localhost)
    if st.session_state.get("authed"):
        return True
    entered = st.text_input("Password", type="password")
    if entered:
        if entered == pw:
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("Incorrect password")
    return False


if not check_password():
    st.stop()


# ------------------------------------------------------------------
# Data / model loading (cached)
# ------------------------------------------------------------------
@st.cache_data
def load_csv(name, **kw):
    p = ROOT / name
    return pd.read_csv(p, **kw) if p.exists() else None


@st.cache_resource(show_spinner="Training models (first run only, about a minute)...")
def train_models():
    """Used when models/ is not deployed: fit the models from train.csv."""
    import statsmodels.formula.api as smf
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    tr = pd.read_csv(ROOT / "train.csv")
    feats = ["hr", "season", "weather3", "weekday", "workingday", "holiday", "yr",
             "temp_c", "hum_pct", "wind_kmh"]
    ols = smf.ols("log_cnt ~ temp_c + hum_pct + wind_kmh + C(hr) * workingday + "
                  "C(season) + C(weather3) + yr", data=tr).fit()
    # smaller than the report's forest, to fit in Streamlit Cloud memory
    rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42, n_jobs=-1)
    gb = GradientBoostingRegressor(n_estimators=600, learning_rate=0.05, max_depth=5,
                                   subsample=0.7, min_samples_leaf=1, random_state=42)
    return {"meta": {"ml_feats": feats, "ml_log": False}, "ols": ols,
            "rf": rf.fit(tr[feats], tr["cnt"]), "gb": gb.fit(tr[feats], tr["cnt"])}


@st.cache_resource
def load_models():
    d = ROOT / "models"
    if not (d / "meta.json").exists():
        return None
    meta = json.loads((d / "meta.json").read_text())
    return {"meta": meta,
            "ols": sm.load(str(d / "ols_int.pkl")),
            "rf": joblib.load(d / "rf.joblib"),
            "gb": joblib.load(d / "gb.joblib")}


train = load_csv("train.csv", parse_dates=["dteday"])
test = load_csv("test.csv", parse_dates=["dteday"])
results = load_csv("all_results.csv", index_col=0)
preds = load_csv("test_predictions.csv", index_col=0, parse_dates=True)
featsel = load_csv("feature_selection_summary.csv", index_col=0)
coefs = load_csv("coef_table.csv", index_col=0)
assump = load_csv("assumption_tests.csv", index_col=0)
boot = load_csv("bootstrap_table.csv", index_col=0)
models = None

if train is None or test is None:
    st.error("train.csv / test.csv not found next to app.py. Run 02_regression.py first.")
    st.stop()

data = pd.concat([train.assign(split="train"), test.assign(split="test")], ignore_index=True)
data["Season"] = data["season"].map({v: k for k, v in SEASONS.items()})
data["Weather"] = data["weather3"].map({v: k for k, v in WEATHER.items()})
data["Day type"] = np.where(data["workingday"] == 1, "Working day", "Non-working day")

# ------------------------------------------------------------------
# Navigation
# ------------------------------------------------------------------
st.sidebar.title("🚲 Bike-Sharing Demand")
page = st.sidebar.radio("Go to", ["Overview", "Explore the data", "Model comparison",
                                  "Actual vs predicted", "Model insights", "Predict demand"])
st.sidebar.caption("Statistical Modeling AAT · UCI Bike Sharing (Capital Bikeshare, 2011-2012)")

# ------------------------------------------------------------------
if page == "Overview":
    st.title("Predicting hourly bike-sharing demand")
    st.write("Comparison of statistical regression models (OLS, Ridge, LASSO) and machine learning models "
             "(Random Forest, Gradient Boosting) for forecasting hourly rentals from weather and calendar "
             "features. **SDG 11** (Sustainable Cities and Communities, target 11.2), secondary link to SDG 13.")
    c = st.columns(4)
    c[0].metric("Hourly records", f"{len(data):,}")
    c[1].metric("Train / test", f"{len(train):,} / {len(test):,}")
    c[2].metric("Mean rentals per hour", f"{data['cnt'].mean():.0f}")
    c[3].metric("Peak hour (max)", f"{data['cnt'].max():,}")
    if results is not None:
        best = results["Test RMSE"].idxmin()
        st.success(f"Best model on the hold-out test set (lowest RMSE): **{best}** "
                   f"(RMSE {results.loc[best, 'Test RMSE']:.1f}, R² {results.loc[best, 'Test R2']:.3f})")
        st.caption("Test set = the last ~20% of hours in time order; no model saw it during training or tuning.")
    st.subheader("Average rentals by hour of day")
    prof = data.groupby(["hr", "Day type"])["cnt"].mean().reset_index()
    st.plotly_chart(px.line(prof, x="hr", y="cnt", color="Day type", markers=True,
                            labels={"hr": "Hour", "cnt": "Mean rentals"}), width="stretch")

# ------------------------------------------------------------------
elif page == "Explore the data":
    st.title("Explore the data")
    f1, f2, f3 = st.columns(3)
    seasons = f1.multiselect("Season", list(SEASONS), default=list(SEASONS))
    weathers = f2.multiselect("Weather", list(WEATHER), default=list(WEATHER))
    years = f3.multiselect("Year", [2011, 2012], default=[2011, 2012])
    d = data[data["Season"].isin(seasons) & data["Weather"].isin(weathers) & data["dteday"].dt.year.isin(years)]
    st.caption(f"{len(d):,} rows selected")
    t1, t2, t3, t4 = st.tabs(["Distribution", "Weather vs demand", "Calendar patterns", "Correlations"])
    with t1:
        log_x = st.checkbox("Log(1 + cnt) scale")
        x = np.log1p(d["cnt"]) if log_x else d["cnt"]
        st.plotly_chart(px.histogram(x, nbins=60, labels={"value": "log(1+cnt)" if log_x else "cnt"}),
                        width="stretch")
        st.write(f"Skewness: **{x.skew():.2f}**")
    with t2:
        var = st.selectbox("Variable", ["temp_c", "hum_pct", "wind_kmh"])
        st.plotly_chart(px.scatter(d.sample(min(4000, len(d)), random_state=1), x=var, y="cnt", color="Season",
                                   opacity=0.4, trendline="lowess"), width="stretch")
    with t3:
        a, b = st.columns(2)
        a.plotly_chart(px.box(d, x="Season", y="cnt"), width="stretch")
        b.plotly_chart(px.box(d, x="Weather", y="cnt"), width="stretch")
        m = d.groupby([d["dteday"].dt.year.rename("Year"), d["dteday"].dt.month.rename("Month")])["cnt"].mean().reset_index()
        st.plotly_chart(px.line(m, x="Month", y="cnt", color=m["Year"].astype(str), markers=True),
                        width="stretch")
    with t4:
        cols = ["cnt", "temp_c", "atemp_c", "hum_pct", "wind_kmh", "hr", "workingday", "weather3", "season", "yr"]
        st.plotly_chart(px.imshow(d[cols].corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                                  zmin=-1, zmax=1, aspect="auto"), width="stretch")

# ------------------------------------------------------------------
elif page == "Model comparison":
    st.title("Model comparison (hold-out test set)")
    if results is None:
        st.warning("all_results.csv not found. Run 03_phase2.py first."); st.stop()
    metric = st.radio("Metric", ["Test RMSE", "Test MAE", "Test R2"], horizontal=True)
    fam = st.multiselect("Family", ["Statistical", "ML"], default=["Statistical", "ML"])
    r = results[results["Family"].isin(fam)].reset_index()
    asc = metric != "Test R2"
    r = r.sort_values(metric, ascending=asc)
    st.plotly_chart(px.bar(r, x=metric, y="Model", color="Family", orientation="h",
                           color_discrete_map={"Statistical": "#4c72b0", "ML": "#dd8452"}),
                    width="stretch")
    st.dataframe(results.round(3), width="stretch")
    st.info("Lower RMSE/MAE and higher R² are better. A large 'Overfit gap' means the model fits the training "
            "data much better than unseen data.")

# ------------------------------------------------------------------
elif page == "Actual vs predicted":
    st.title("Actual vs predicted")
    if preds is None:
        st.warning("test_predictions.csv not found. Run 03_phase2.py first."); st.stop()
    names = [c for c in preds.columns if c != "actual"]
    chosen = st.multiselect("Models", names, default=[n for n in names if n in
                            ("OLS (log, hr x workingday)", "Random Forest", "Gradient Boosting")] or names[:2])
    lo, hi = preds.index.min().date(), preds.index.max().date()
    start = st.slider("Start date", lo, hi, lo)
    span = st.slider("Days to show", 1, 30, 7)
    w = preds[(preds.index >= pd.Timestamp(start)) & (preds.index < pd.Timestamp(start) + pd.Timedelta(days=span))]
    fig = go.Figure()
    fig.add_scatter(x=w.index, y=w["actual"], name="Actual", line=dict(color="black", width=3))
    for m in chosen:
        fig.add_scatter(x=w.index, y=w[m], name=m, mode="lines")
    fig.update_layout(yaxis_title="Rentals per hour", height=480)
    st.plotly_chart(fig, width="stretch")
    if chosen:
        sc = px.scatter(preds.sample(min(3000, len(preds)), random_state=1), x="actual", y=chosen[0], opacity=0.4,
                        title=f"{chosen[0]}: predicted vs actual (test set sample)")
        mx = float(preds["actual"].max())
        sc.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(color="red", dash="dash"))
        st.plotly_chart(sc, width="stretch")

# ------------------------------------------------------------------
elif page == "Model insights":
    st.title("Model insights")
    t1, t2, t3, t4 = st.tabs(["Feature selection", "Regression coefficients", "Assumption tests", "Bootstrap"])
    with t1:
        if featsel is not None:
            st.dataframe(featsel, width="stretch")
            st.caption("True = kept by that method. Variables kept by most methods are the most reliable drivers.")
        else:
            st.warning("feature_selection_summary.csv not found.")
    with t2:
        if coefs is not None:
            show_hr = st.checkbox("Include hour-of-day dummies", value=False)
            c = coefs if show_hr else coefs[~coefs.index.str.contains(r"C\(hr\)")]
            st.dataframe(c.round(4), width="stretch")
            st.caption("Log model: pct_effect = % change in rentals for a one-unit increase, other variables fixed.")
        else:
            st.warning("coef_table.csv not found.")
    with t3:
        if assump is not None:
            st.dataframe(assump.round(4), width="stretch")
            st.caption("p < 0.05 means the assumption is rejected. With ~14,000 rows tests are very sensitive, "
                       "so also judge the diagnostic plots. Durbin-Watson near 2 = independent residuals.")
        else:
            st.warning("assumption_tests.csv not found.")
    with t4:
        if boot is not None:
            st.dataframe(boot.round(5), width="stretch")
            st.caption("Block-bootstrap standard errors larger than OLS standard errors indicate autocorrelated residuals.")
        else:
            st.warning("bootstrap_table.csv not found.")

# ------------------------------------------------------------------
elif page == "Predict demand":
    st.title("Predict demand for given conditions")
    models = load_models() or train_models()
    meta = models["meta"]
    c1, c2, c3 = st.columns(3)
    hour = c1.slider("Hour of day", 0, 23, 8)
    temp = c1.slider("Temperature (°C)", -5.0, 40.0, 20.0)
    hum = c2.slider("Humidity (%)", 0, 100, 60)
    wind = c2.slider("Wind speed (km/h)", 0, 60, 12)
    season = c3.selectbox("Season", list(SEASONS), index=2)
    weather = c3.selectbox("Weather", list(WEATHER))
    day_type = c3.selectbox("Day type", ["Working day", "Weekend", "Holiday"])
    yr = c1.selectbox("Year of operation", ["2011 (first year)", "2012 (second year)"], index=1)

    # train.csv may store temp_c as temp * 41; convert real degrees to that scale
    temp_model = (temp + 8) / 47 * 41 if train["temp_c"].min() >= 0 else temp

    def build(hrs):
        wd = 1 if day_type == "Working day" else 0
        return pd.DataFrame({
            "hr": hrs, "season": SEASONS[season], "weather3": WEATHER[weather],
            "weekday": 2 if day_type != "Weekend" else 6, "workingday": wd,
            "holiday": 1 if day_type == "Holiday" else 0, "yr": 1 if yr.startswith("2012") else 0,
            "temp_c": temp_model, "hum_pct": float(hum), "wind_kmh": float(wind)})

    def predict_all(X):
        out = {"OLS (log, hr x workingday)": np.clip(np.expm1(models["ols"].predict(X)), 0, None)}
        Xm = X[meta["ml_feats"]]
        for key, label in [("rf", "Random Forest"), ("gb", "Gradient Boosting")]:
            p = models[key].predict(Xm)
            out[label] = np.clip(np.expm1(p) if meta["ml_log"] else p, 0, None)
        return out

    now = predict_all(build([hour]))
    cols = st.columns(len(now))
    for col, (name, v) in zip(cols, now.items()):
        col.metric(name, f"{float(np.asarray(v)[0]):.0f} bikes/hour")
    spread = [float(np.asarray(v)[0]) for v in now.values()]
    st.caption(f"Models disagree by up to {max(spread) - min(spread):.0f} bikes/hour for these conditions; "
               "a wide gap means the inputs are unusual and the prediction is less certain.")

    curve = predict_all(build(list(range(24))))
    long = pd.DataFrame({"Hour": list(range(24)) * len(curve),
                         "Model": np.repeat(list(curve), 24),
                         "Predicted rentals": np.concatenate([np.asarray(v) for v in curve.values()])})
    fig = px.line(long, x="Hour", y="Predicted rentals", color="Model", markers=True,
                  title="Predicted demand across the day under these conditions")
    fig.add_vline(x=hour, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, width="stretch")
    st.caption("Use case: operators can compare scenarios (for example rain vs clear) to decide how many bikes "
               "to place at stations before the morning and evening peaks.")
