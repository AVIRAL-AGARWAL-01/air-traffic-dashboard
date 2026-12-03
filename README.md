# Air Traffic Data Analysis Dashboard

Streamlit dashboard for passenger trends, operating costs, seasonality, forecasting and route clustering.

## Run
    pip install -r requirements.txt
    python make_sample_data.py
    streamlit run app.py

## Data
`sample_data.csv` is **synthetic** and for demonstration only. Upload your own CSV in the sidebar with
columns: `date, airline, route, flights, passengers, operating_cost`.

## Method
- Cleaning: type conversion, removal of missing, duplicate and invalid rows.
- Forecasting: ridge regression on trend and month, compared with a seasonal naive baseline.
- Clustering: K-means on passengers per flight, cost per passenger and flight count.
