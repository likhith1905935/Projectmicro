
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import requests
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Weather Analytics",
    page_icon="🌦️",
    layout="wide"
)

st.title("🌦️ Weather Data Analytics Dashboard")
st.markdown(
    "### Interactive Weather Monitoring and Analysis System"
)

st.caption(
    "Analyze temperature, humidity, rainfall and wind speed "
    "across multiple cities."
)

# =====================================
# 2. LOAD DATASET
# =====================================

@st.cache_data
def load_data():
    data = pd.read_csv("weather_data.csv")

    data["Date"] = pd.to_datetime(data["Date"])

    data = data.drop_duplicates()

    data = data.dropna(
        subset=[
            "Date", "City", "Temperature",
            "Humidity", "Rainfall", "WindSpeed"
        ]
    )

    return data


try:
    df = load_data()

except FileNotFoundError:
    st.error(
        "Dataset not found! Please run create_dataset.py first."
    )
    st.stop()


# =====================================
# 3. SIDEBAR FILTERS
# =====================================

st.sidebar.title("⚙️ Dashboard Controls")

st.sidebar.write("Select your analysis preferences.")

city_options = ["All Cities"] + sorted(
    df["City"].unique().tolist()
)

selected_city = st.sidebar.selectbox(
    "Select City",
    city_options
)

start_date = st.sidebar.date_input(
    "Start Date",
    value=df["Date"].min().date(),
    min_value=df["Date"].min().date(),
    max_value=df["Date"].max().date()
)

end_date = st.sidebar.date_input(
    "End Date",
    value=df["Date"].max().date(),
    min_value=df["Date"].min().date(),
    max_value=df["Date"].max().date()
)

if start_date > end_date:
    st.error("Start date cannot be after end date.")
    st.stop()


# =====================================
# 4. FILTER DATA
# =====================================

filtered_df = df[
    (df["Date"].dt.date >= start_date) &
    (df["Date"].dt.date <= end_date)
]

if selected_city != "All Cities":

    filtered_df = filtered_df[
        filtered_df["City"] == selected_city
    ]

if filtered_df.empty:
    st.warning("No data available for selected filters.")
    st.stop()


# =====================================
# 5. WEATHER SUMMARY
# =====================================

st.divider()

st.subheader("📊 Weather Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Average Temperature",
    f"{filtered_df['Temperature'].mean():.1f} °C"
)

col2.metric(
    "Maximum Temperature",
    f"{filtered_df['Temperature'].max()} °C"
)

col3.metric(
    "Average Humidity",
    f"{filtered_df['Humidity'].mean():.1f}%"
)

col4.metric(
    "Total Rainfall",
    f"{filtered_df['Rainfall'].sum()} mm"
)


# =====================================
# 6. TEMPERATURE ANALYSIS
# =====================================

st.divider()

st.subheader("🌡️ Temperature Analysis")

fig1 = px.line(
    filtered_df,
    x="Date",
    y="Temperature",
    color="City",
    markers=True,
    title="Daily Temperature Trends",
    labels={
        "Temperature": "Temperature (°C)",
        "Date": "Date"
    }
)

st.plotly_chart(
    fig1,
    use_container_width=True
)


# =====================================
# 7. HUMIDITY ANALYSIS
# =====================================

st.subheader("💧 Humidity Analysis")

fig2 = px.bar(
    filtered_df,
    x="Date",
    y="Humidity",
    color="City",
    barmode="group",
    title="Daily Humidity Levels",
    labels={
        "Humidity": "Humidity (%)"
    }
)

st.plotly_chart(
    fig2,
    use_container_width=True
)


# =====================================
# 8. RAINFALL ANALYSIS
# =====================================

st.subheader("🌧️ Rainfall Analysis")

fig3 = px.bar(
    filtered_df,
    x="Date",
    y="Rainfall",
    color="City",
    barmode="group",
    title="Daily Rainfall Distribution",
    labels={
        "Rainfall": "Rainfall (mm)"
    }
)

st.plotly_chart(
    fig3,
    use_container_width=True
)


# =====================================
# 9. TEMPERATURE VS HUMIDITY
# =====================================

st.subheader("📈 Temperature vs Humidity")

fig4 = px.scatter(
    filtered_df,
    x="Temperature",
    y="Humidity",
    color="City",
    size="Rainfall",
    hover_data=["Date"],
    title="Relationship Between Temperature and Humidity"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)


# =====================================
# 10. WIND SPEED ANALYSIS
# =====================================

st.subheader("💨 Wind Speed Analysis")

fig5 = px.bar(
    filtered_df,
    x="Date",
    y="WindSpeed",
    color="City",
    barmode="group",
    title="Daily Wind Speed",
    labels={
        "WindSpeed": "Wind Speed (km/h)"
    }
)

st.plotly_chart(
    fig5,
    use_container_width=True
)


# =====================================
# 11. WEATHER DATA TABLE
# =====================================

st.divider()

st.subheader("📋 Weather Records")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)


# =====================================
# 12. DOWNLOAD DATASET
# =====================================

csv_data = filtered_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Weather Data",
    data=csv_data,
    file_name="weather_analysis.csv",
    mime="text/csv"
)


# =====================================
# 13. AUTOMATIC WEATHER INSIGHTS
# =====================================

st.divider()

st.subheader("🔍 Weather Insights")

highest_temp = filtered_df.loc[
    filtered_df["Temperature"].idxmax()
]

highest_rain = filtered_df.loc[
    filtered_df["Rainfall"].idxmax()
]

st.write(
    f"🌡️ Highest temperature: "
    f"{highest_temp['Temperature']} °C in "
    f"{highest_temp['City']} on "
    f"{highest_temp['Date'].date()}"
)

st.write(
    f"🌧️ Highest rainfall: "
    f"{highest_rain['Rainfall']} mm in "
    f"{highest_rain['City']} on "
    f"{highest_rain['Date'].date()}"
)

st.write(
    f"💨 Average wind speed: "
    f"{filtered_df['WindSpeed'].mean():.2f} km/h"
)

st.success(
    "Weather Data Analysis Completed Successfully!"
)


# =====================================
# 14. MACHINE-LEARNING WEATHER PREDICTIONS
# =====================================

st.divider()
st.header("🤖 Machine Learning Weather Predictions")
st.markdown(
    "This section uses historical monthly weather patterns to estimate "
    "the next 12 months. These are experimental statistical estimates, "
    "not official weather forecasts."
)

# Forecast the full available history, not just the dates selected in the
# historical dashboard filters. The selected city filter is still respected.
if selected_city == "All Cities":
    prediction_cities = sorted(df["City"].dropna().unique().tolist())
else:
    prediction_cities = [selected_city]

weather_variables = {
    "Temperature": {"column": "Temperature", "aggregation": "mean", "unit": "°C"},
    "Rainfall": {"column": "Rainfall", "aggregation": "sum", "unit": "mm"},
    "Humidity": {"column": "Humidity", "aggregation": "mean", "unit": "%"},
    "Wind speed": {"column": "WindSpeed", "aggregation": "mean", "unit": "km/h"}
}


def make_time_features(month_dates, origin_period):
    """Create trend and annual-cycle features for monthly observations."""
    periods = month_dates.dt.to_period("M")
    trend = (periods.astype("int64") - origin_period.ordinal).astype(float)
    month_number = month_dates.dt.month.astype(float)
    return pd.DataFrame({
        "trend": trend,
        "month_sin": np.sin(2 * np.pi * month_number / 12),
        "month_cos": np.cos(2 * np.pi * month_number / 12)
    })


@st.cache_data(show_spinner=False)
def build_monthly_predictions(data, city, variable_name):
    """Fit a seasonal Ridge regression and predict the next 12 months."""
    settings = weather_variables[variable_name]
    city_data = data[data["City"] == city].copy()
    city_data["Date"] = pd.to_datetime(city_data["Date"])

    monthly = city_data.set_index("Date")[settings["column"]].resample("MS").agg(
        settings["aggregation"]
    ).dropna().reset_index()
    monthly.columns = ["Date", "Actual"]
    monthly = monthly.sort_values("Date").reset_index(drop=True)

    if len(monthly) < 18:
        return None

    origin_period = monthly["Date"].min().to_period("M")
    features = make_time_features(monthly["Date"], origin_period)
    values = monthly["Actual"].astype(float)

    # Hold out the latest six months for a chronological validation check.
    validation_size = min(6, max(3, len(monthly) // 5))
    train_x = features.iloc[:-validation_size]
    test_x = features.iloc[-validation_size:]
    train_y = values.iloc[:-validation_size]
    test_y = values.iloc[-validation_size:]

    validation_model = Ridge(alpha=10.0)
    validation_model.fit(train_x, train_y)
    validation_predictions = validation_model.predict(test_x)

    mae = mean_absolute_error(test_y, validation_predictions)
    rmse = np.sqrt(mean_squared_error(test_y, validation_predictions))
    r2 = r2_score(test_y, validation_predictions) if len(test_y) >= 2 else np.nan

    # Refit using all available monthly observations for future estimates.
    final_model = Ridge(alpha=10.0)
    final_model.fit(features, values)

    last_month = monthly["Date"].max().to_period("M")
    future_periods = pd.period_range(last_month + 1, periods=48, freq="M")
    future_dates = future_periods.to_timestamp()
    future_features = make_time_features(pd.Series(future_dates), origin_period)
    future_values = final_model.predict(future_features)

    # Keep predictions within physically meaningful ranges.
    if variable_name == "Rainfall":
        future_values = np.maximum(future_values, 0)
    elif variable_name == "Humidity":
        future_values = np.clip(future_values, 0, 100)
    elif variable_name == "Wind speed":
        future_values = np.maximum(future_values, 0)

    forecast = pd.DataFrame({
        "Date": future_dates,
        "Predicted": future_values,
        "City": city,
        "Variable": variable_name
    })
    history = monthly.copy()
    history["City"] = city
    history["Variable"] = variable_name

    return history, forecast, {"MAE": mae, "RMSE": rmse, "R2": r2, "n": len(monthly)}


st.subheader("📅 Choose prediction city and weather parameter")
pred_col1, pred_col2 = st.columns(2)
with pred_col1:
    prediction_city = st.selectbox(
        "City for prediction", prediction_cities, key="prediction_city"
    )
with pred_col2:
    prediction_variable = st.selectbox(
        "Weather parameter", list(weather_variables.keys()), key="prediction_variable"
    )

result = build_monthly_predictions(df, prediction_city, prediction_variable)

if result is None:
    st.warning("At least 18 months of valid data are needed to train this model.")
else:
    history, forecast, metrics = result
    unit = weather_variables[prediction_variable]["unit"]

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Validation MAE", f"{metrics['MAE']:.2f} {unit}")
    metric2.metric("Validation RMSE", f"{metrics['RMSE']:.2f} {unit}")
    metric3.metric("Historical months", str(metrics["n"]))

    st.caption(
        "Validation uses the latest six (or approximately 20%) historical months "
        "as a time-ordered holdout. MAE and RMSE are errors in the displayed unit. "
        "R² is not shown because a short holdout can make it unstable."
    )

    history_plot = history[["Date", "Actual"]].copy()
    history_plot["Series"] = "Historical actual"
    future_plot = forecast[["Date", "Predicted"]].rename(columns={"Predicted": "Actual"})
    future_plot["Series"] = "ML estimate"
    combined_plot = pd.concat([history_plot, future_plot], ignore_index=True)

    prediction_fig = px.line(
        combined_plot,
        x="Date",
        y="Actual",
        color="Series",
        markers=True,
        title=f"Historical and next-12-month {prediction_variable.lower()} — {prediction_city}",
        labels={"Actual": f"{prediction_variable} ({unit})", "Date": "Month"}
    )
    st.plotly_chart(prediction_fig, use_container_width=True)

    st.subheader("Predicted monthly values")
    display_forecast = forecast.copy()
    display_forecast["Date"] = display_forecast["Date"].dt.strftime("%B %Y")
    display_forecast["Predicted"] = display_forecast["Predicted"].round(2)
    st.dataframe(display_forecast, use_container_width=True, hide_index=True)

    forecast_csv = forecast.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download 48-month prediction",
        data=forecast_csv,
        file_name=f"{prediction_city}_{prediction_variable.lower().replace(' ', '_')}_prediction.csv",
        mime="text/csv"
    )

# =====================================
# 15. YEARLY ESTIMATES
# =====================================

st.divider()
st.subheader("📆 Yearly Weather Estimates")
st.markdown(
    "Yearly values below are calculated by aggregating the next 12-month "
    "monthly model estimates. They are indicative trend estimates, not "
    "independent long-range weather forecasts."
)

if result is not None:
    # Extend the same seasonal regression to 36 months for an exploratory
    # three-year annual trend. This horizon is substantially less certain.
    city_history = df[df["City"] == prediction_city].copy()
    city_history["Date"] = pd.to_datetime(city_history["Date"])
    setting = weather_variables[prediction_variable]
    monthly_training = city_history.set_index("Date")[setting["column"]].resample("MS").agg(
        setting["aggregation"]
    ).dropna().reset_index()
    monthly_training.columns = ["Date", "Actual"]
    origin = monthly_training["Date"].min().to_period("M")
    train_features = make_time_features(monthly_training["Date"], origin)
    long_model = Ridge(alpha=10.0)
    long_model.fit(train_features, monthly_training["Actual"].astype(float))
    last_period = monthly_training["Date"].max().to_period("M")
    long_dates = pd.period_range(last_period + 1, periods=36, freq="M").to_timestamp()
    long_features = make_time_features(pd.Series(long_dates), origin)
    long_values = long_model.predict(long_features)

    if prediction_variable == "Rainfall":
        long_values = np.maximum(long_values, 0)
    elif prediction_variable == "Humidity":
        long_values = np.clip(long_values, 0, 100)
    elif prediction_variable == "Wind speed":
        long_values = np.maximum(long_values, 0)

    long_term = pd.DataFrame({"Date": long_dates, "Predicted": long_values})
    long_term["Year"] = long_term["Date"].dt.year
    yearly_summary = long_term.groupby("Year")["Predicted"].agg(
        "sum" if prediction_variable == "Rainfall" else "mean"
    ).reset_index()
    yearly_summary.columns = ["Year", f"Estimated {prediction_variable}"]
    yearly_summary[f"Estimated {prediction_variable}"] = yearly_summary[
        f"Estimated {prediction_variable}"
    ].round(2)

    yearly_fig = px.bar(
        yearly_summary,
        x="Year",
        y=f"Estimated {prediction_variable}",
        title=f"Exploratory 3-year {prediction_variable.lower()} trend — {prediction_city}",
        labels={f"Estimated {prediction_variable}": f"{prediction_variable} ({unit})"},
        text_auto=".2f"
    )
    st.plotly_chart(yearly_fig, use_container_width=True)
    st.dataframe(yearly_summary, use_container_width=True, hide_index=True)
    st.warning(
        "These 3-year values are extrapolations from only three years of history. "
        "They are useful for demonstrating a modelling workflow, not for making "
        "reliable operational weather decisions."
    )
else:
    st.info("Yearly estimates will appear when a city has enough historical data.")

# =====================================
# 16. FUTURE SEASONAL TREND ANALYSIS
# =====================================

st.divider()
st.header("🌦️ Future Seasonal Trend Analysis")
st.markdown(
    "Seasonal groups are approximate and vary by city. In particular, "
    "Chennai's main rainy season often differs from Bengaluru and Mumbai. "
    "The graph compares historical monthly averages with the model's next-12-month estimates."
)

season_city = st.selectbox(
    "Select city for seasonal analysis", prediction_cities, key="season_city"
)
season_variable = st.selectbox(
    "Select parameter for seasonal analysis", list(weather_variables.keys()),
    key="season_variable"
)
season_result = build_monthly_predictions(df, season_city, season_variable)

if season_result is not None:
    season_history, season_future, season_metrics = season_result

    def assign_season(row):
        month = row.month
        if season_city == "Chennai":
            if month in [10, 11, 12]:
                return "Northeast monsoon (Oct–Dec)"
            if month in [3, 4, 5]:
                return "Hot season (Mar–May)"
            if month in [6, 7, 8, 9]:
                return "Southwest monsoon period (Jun–Sep)"
            return "Cool season (Jan–Feb)"
        else:
            if month in [6, 7, 8, 9]:
                return "Southwest monsoon (Jun–Sep)"
            if month in [3, 4, 5]:
                return "Hot season (Mar–May)"
            if month in [10, 11]:
                return "Post-monsoon (Oct–Nov)"
            return "Cool season (Dec–Feb)"

    season_history["Season"] = season_history["Date"].apply(assign_season)
    season_future["Season"] = season_future["Date"].apply(assign_season)
    aggregation = "sum" if season_variable == "Rainfall" else "mean"

    if season_variable == "Rainfall":
        # Compare an average historical seasonal total per year with one
        # estimated future seasonal total; avoid summing three years together.
        season_history["Year"] = season_history["Date"].dt.year
        historical_by_year = season_history.groupby(["Year", "Season"])["Actual"].sum().reset_index()
        historical_seasons = historical_by_year.groupby("Season")["Actual"].mean().reset_index()
    else:
        historical_seasons = season_history.groupby("Season")["Actual"].mean().reset_index()
    historical_seasons["Period"] = "Historical average per season"
    future_seasons = season_future.groupby("Season")["Predicted"].agg(aggregation).reset_index()
    future_seasons = future_seasons.rename(columns={"Predicted": "Actual"})
    future_seasons["Period"] = "Next 12-month estimates"
    seasonal_comparison = pd.concat(
        [historical_seasons, future_seasons], ignore_index=True
    )

    seasonal_fig = px.bar(
        seasonal_comparison,
        x="Season",
        y="Actual",
        color="Period",
        barmode="group",
        title=f"Historical vs estimated seasonal {season_variable.lower()} — {season_city}",
        labels={"Actual": f"{season_variable} ({weather_variables[season_variable]['unit']})"}
    )
    st.plotly_chart(seasonal_fig, use_container_width=True)
    st.dataframe(seasonal_comparison.round(2), use_container_width=True, hide_index=True)
else:
    st.info("Seasonal analysis needs at least 18 months of historical data.")

st.info(
    "Important: machine-learning estimates are based only on the supplied "
    "historical dataset. They cannot predict unexpected events such as cyclones, "
    "heatwaves or sudden monsoon changes. Use an operational weather service "
    "for actual day-to-day forecasts."
)

st.caption(
    "Academic mini-project | Python, Pandas, Plotly and Streamlit"
)
