import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Olist Order Forecast", layout="wide")

# Increase axis and legend text on all dashboard charts.
@alt.theme.register("dashboard_fonts", enable=True)
def dashboard_fonts():
    return {
        "config": {
            "axis": {"labelFontSize": 16, "titleFontSize": 18},
            "legend": {"labelFontSize": 16, "titleFontSize": 18},
        }
    }


folder = "data/dashboard/"

weekly = pd.read_csv(folder + "weekly_orders.csv", parse_dates=["week_end"])
future = pd.read_csv(folder + "future_forecast.csv", parse_dates=["week_end"])
results = pd.read_csv(folder + "model_comparison.csv")
backtest = pd.read_csv(folder + "backtest_predictions.csv", parse_dates=["week_end"])

weekly = weekly.set_index("week_end")
future = future.set_index("week_end")
results = results.set_index("Method")
backtest = backtest.set_index("week_end")

st.title("Olist Order Forecast")
st.caption(f"Historical data through {weekly.index[-1]:%d %B %Y}")

page1, page2 = st.tabs(["Forecast", "Model results"])

with page1:
    forecast_total = future["Linear Regression"].sum()
    previous_total = weekly["order_count"].tail(4).sum()
    change = (forecast_total / previous_total - 1) * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Forecast orders: next four weeks", f"{forecast_total:,.0f}")
    col2.metric("Actual orders: previous four weeks", f"{previous_total:,.0f}")
    col3.metric("Projected change", f"{change:.1f}%")

    st.subheader("Recent orders and four-week forecasts")
    history = weekly.tail(12).rename(columns={"order_count": "Actual"})
    st.line_chart(history.join(future, how="outer"))

    st.subheader("Weekly forecast and benchmarks")
    st.dataframe(future.round(1))

with page2:
    st.subheader("Model comparison")
    st.dataframe(results[[
        "Validation MAE", "Final period MAE",
        "Validation WAPE (%)", "Final period WAPE (%)"
    ]].round(2))

    st.subheader("Average error: orders per week")
    st.bar_chart(results[["Validation MAE", "Final period MAE"]], stack=False)

    st.subheader("Actual versus predicted: final four weeks")
    st.line_chart(backtest)

    st.write("Linear Regression has the lowest validation MAE. "
             "The last-week benchmark performs best in the final four weeks.")
    st.caption("The final period was examined previously; its results are exploratory.")
