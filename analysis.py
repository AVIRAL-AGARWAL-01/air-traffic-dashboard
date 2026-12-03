import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

REQUIRED = ["date", "airline", "route", "flights", "passengers", "operating_cost"]


def clean(df):
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[REQUIRED].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in REQUIRED[3:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().drop_duplicates()
    df = df[(df["flights"] > 0) & (df["passengers"] >= 0) & (df["operating_cost"] >= 0)]
    return df.assign(month=df["date"].dt.to_period("M").dt.to_timestamp())


def monthly_passengers(df):
    s = df.groupby("month")["passengers"].sum().asfreq("MS")
    return s.interpolate()


def _features(index, start):
    t = (index.year - start.year) * 12 + index.month - start.month
    x = pd.get_dummies(pd.Categorical(index.month, categories=range(1, 13))).astype(float)
    x["trend"] = np.asarray(t) / 12
    return x.to_numpy()


def fit_predict(train, future):
    start = train.index[0]
    model = Ridge(alpha=0.1).fit(_features(train.index, start), train)
    return pd.Series(model.predict(_features(future, start)), index=future)


def forecast(series, horizon=12):
    """Return the forecast and hold-out MAPE for the model and a seasonal naive baseline."""
    if len(series) < 36:
        raise ValueError("Forecasting needs at least 36 months of data.")
    train, test = series[:-12], series[-12:]
    mape = lambda p: float(np.mean(np.abs((test.values - p) / test.values)) * 100)
    scores = {"model": mape(fit_predict(train, test.index).values),
              "baseline": mape(train[-12:].values)}
    future = pd.date_range(series.index[-1], periods=horizon + 1, freq="MS")[1:]
    return fit_predict(series, future), scores


def cluster_routes(df, k=3):
    g = df.groupby("route")[["flights", "passengers", "operating_cost"]].sum()
    feats = pd.DataFrame({
        "passengers_per_flight": g["passengers"] / g["flights"],
        "cost_per_passenger": g["operating_cost"] / g["passengers"].replace(0, np.nan),
        "flights": g["flights"],
    }).dropna()
    k = min(k, len(feats))
    labels = KMeans(k, n_init=10, random_state=42).fit_predict(StandardScaler().fit_transform(feats))
    return feats.assign(cluster=labels.astype(str))
