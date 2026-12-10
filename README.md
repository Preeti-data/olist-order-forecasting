# Olist Order Forecast

## 1. Project Overview

An Ironhack Data Analytics capstone forecasting **customer orders for the next four weeks** to support workload and capacity planning. It compares three regression models with simple benchmarks and presents results in Streamlit.

## 2. Research Questions

- How many orders are expected in each of the next four weeks?
- Can machine learning improve on last-week and four-week-average forecasts?
- Is the improvement consistent enough to support planning decisions?

**Target:** four future weekly order counts, predicted together from one forecast cutoff.

## 3. Dataset Description

**Source:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

Nine related tables were inspected. Forecasting uses `olist_orders_dataset.csv`: **99,441 records**, with `order_id` identifying orders and `order_purchase_timestamp` providing purchase dates.

The selected series contains **84 weeks and 97,845 orders**, from **9 January 2017 to 19 August 2018**. Sunday-labelled counts cover Monday–Sunday and include all statuses, including cancelled orders.

### Data Quality and Preparation

- Order IDs are unique, and purchase timestamps contain no missing values.
- Dates were converted to datetime; missing approval and delivery dates were retained because the target counts orders placed.
- Sparse boundary periods were investigated; exclusions remain provisional.
- Distinct orders were aggregated weekly and exported to `data/clean/weekly_orders.csv`.

**Inputs:** the latest four weekly counts and their mean. Linear Regression omits the redundant mean.

## 4. Methodology

1. **Explore** data quality, coverage, monthly volumes, and weekly trends.
2. **Split chronologically:** four expanding windows within the first 80 weeks produce **16 validation forecasts per method**. Reserve the final four weeks for later evaluation.
3. **Prevent leakage:** rebuild inputs and targets from each window's history and fit preprocessing within its pipeline.
4. **Compare** Linear Regression with nonlinear Random Forest and LightGBM models, plus last-week and four-week-mean benchmarks.
5. **Evaluate** identical dates using pooled **MAE** for selection, plus MSE, RMSE, and WAPE. Check errors by window and horizon.
6. **Refit** after final-period evaluation using all 84 weeks to forecast the next four.

The previously examined final period provides **exploratory evaluation**, not independent confirmation. It does not change the validation-based choice.

## 5. Key Findings

MAE (mean absolute error) measures the average weekly forecast miss in orders; **lower is better**.

| Method | Validation MAE | Final-period MAE |
|---|---:|---:|
| Linear Regression | **209.48** | 359.95 |
| Four-week-mean benchmark | 221.00 | 572.75 |
| Random Forest | 247.44 | 302.41 |
| Last-week benchmark | 285.38 | **229.75** |
| LightGBM | 331.96 | 353.19 |

Linear Regression improves validation MAE by **5.21%** over the best benchmark, winning in **two of four windows**. The last-week benchmark wins the final period; there is no consistent machine-learning advantage.

The refitted model projects **6,665 orders for 20 August–16 September 2018**, **11.9% below** the preceding four weeks. Benchmarks project **7,500–7,567**. These historical scenarios are not prediction intervals.

## 6. Conclusions, Limitations, and Business Recommendations

The requested estimates are available; operational usefulness needs confirmation. Use the forecasts in a **monitored capacity-planning pilot**, keep adjustments flexible, and review underforecasting weekly.

Main limitations:

- **Small sample:** 73 development examples, four validation windows, and 77 examples after full-history refitting.
- **Limited confirmation:** changing rankings and a previously inspected final period.
- **Coverage and seasonality:** provisional exclusions and fewer than two annual cycles.
- **Missing information:** no calendar, promotion, price, or disruption inputs; no evaluated prediction intervals.
- **Business translation:** order counts alone do not determine staffing, product-level stock, or savings.

Agree acceptable forecast errors and service risks with operations before making fixed capacity commitments.

## 7. Next Steps

- Verify data coverage and the appropriate order-status target.
- Test longer lags and calendar or promotion features known at forecast time.
- Evaluate on fresh chronological periods against unchanged benchmarks.
- Connect forecast errors to capacity costs and monitor weekly.
- Save the fitted pipeline with `joblib` under `models/` and document its inputs. This export is a next step.

## 8. Repository Structure

| Path | Purpose |
|---|---|
| `data/raw/` | Original Olist CSVs |
| `data/clean/weekly_orders.csv` | Prepared series: `week_end`, `order_count` |
| `data/dashboard/` | Exported forecasts and evaluation results |
| `notebooks/` | Exploration and model comparison notebooks |
| `app/app.py` | Two-tab Streamlit dashboard |
| `figures/`, `slides/` | Charts and presentation materials |
| `pyproject.toml`, `uv.lock` | Dependencies and locked environment |

## 9. Streamlit Dashboard and Local Setup

Two tabs display saved results:

- **Forecast:** recent history, four-week forecasts, totals, and benchmarks.
- **Model results:** MAE and WAPE comparison, error chart, and final-period actuals versus predictions.

**Required CSVs in `data/dashboard/`:** `weekly_orders.csv`, `future_forecast.csv`, `model_comparison.csv`, and `backtest_predictions.csv`.

**Additional exports:** `validation_predictions.csv`, `forecast_summary.csv`, `window_mae.csv`, and `horizon_mae.csv`.

From the repository root, with **uv** installed:

```bash
uv sync
uv run jupyter notebook
```

Run the preparation and comparison notebooks from `notebooks/`, including forecast and export cells. Use `data/dashboard/` consistently in the exports and the app's `folder` setting.

Launch the dashboard from the repository root:

```bash
uv run streamlit run app/app.py
```

If needed, install Streamlit with `uv add streamlit`. The dashboard does not retrain models.
