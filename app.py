import pandas as pd
import streamlit as st

from analysis import clean, cluster_routes, forecast, monthly_passengers

st.set_page_config(page_title="Air Traffic Dashboard", layout="wide")
st.title("Air Traffic Data Analysis Dashboard")

upload = st.sidebar.file_uploader("Upload CSV", type="csv")
if upload is None:
    st.warning("Showing synthetic sample data, not real air traffic records.")
try:
    df = clean(pd.read_csv(upload if upload is not None else "sample_data.csv"))
except (ValueError, FileNotFoundError) as e:
    st.error(str(e))
    st.stop()

airlines = st.sidebar.multiselect("Airlines", sorted(df["airline"].unique()))
if airlines:
    df = df[df["airline"].isin(airlines)]
if df.empty:
    st.error("No valid rows to show.")
    st.stop()

a, b, c = st.columns(3)
a.metric("Passengers", f"{df['passengers'].sum():,.0f}")
b.metric("Flights", f"{df['flights'].sum():,.0f}")
c.metric("Operating cost", f"{df['operating_cost'].sum():,.0f}")

monthly = df.groupby("month")[["passengers", "operating_cost"]].sum()
st.subheader("Monthly passengers")
st.line_chart(monthly["passengers"])
st.subheader("Monthly operating cost")
st.line_chart(monthly["operating_cost"])
st.subheader("Seasonality: average passengers by calendar month")
st.bar_chart(monthly["passengers"].groupby(monthly.index.month).mean())

st.subheader("Cost per passenger by route")
r = df.groupby("route")[["operating_cost", "passengers"]].sum()
st.bar_chart(r["operating_cost"] / r["passengers"])

st.subheader("12-month passenger forecast")
try:
    series = monthly_passengers(df)
    pred, scores = forecast(series)
    st.line_chart(pd.DataFrame({"actual": series, "forecast": pred}))
    st.write(f"Last-12-month test MAPE: model {scores['model']:.1f}%, "
             f"seasonal naive baseline {scores['baseline']:.1f}%")
except ValueError as e:
    st.info(str(e))

st.subheader("Route clusters")
st.dataframe(cluster_routes(df))
st.download_button("Download monthly report", monthly.to_csv(), "monthly_report.csv")
