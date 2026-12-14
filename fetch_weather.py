
import pandas as pd
import requests
from datetime import date, timedelta

# Historical period: approximately 3 years
end_date = date.today() - timedelta(days=6)
start_date = end_date - timedelta(days=365 * 3)

cities = {
    "Bengaluru": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Mumbai": (19.0760, 72.8777)
}

all_data = []

print("Downloading 3 years of historical weather data...")

for city, (lat, lon) in cities.items():

    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "wind_speed_10m"
        ],
        "timezone": "Asia/Kolkata",
        "wind_speed_unit": "kmh"
    }

    print("Downloading", city)

    response = requests.get(
        url, params=params, timeout=120
    )
    response.raise_for_status()

    hourly = pd.DataFrame(response.json()["hourly"])

    hourly["Date"] = pd.to_datetime(
        hourly["time"]
    ).dt.date

    daily = hourly.groupby("Date").agg(
        Temperature=("temperature_2m", "mean"),
        Humidity=("relative_humidity_2m", "mean"),
        Rainfall=("precipitation", "sum"),
        WindSpeed=("wind_speed_10m", "mean")
    ).reset_index()

    daily["City"] = city

    all_data.append(daily)

    print(city, "completed!")

# Combine all cities
final_df = pd.concat(all_data, ignore_index=True)

final_df["Date"] = pd.to_datetime(final_df["Date"])

final_df = final_df[
    ["Date", "City", "Temperature",
     "Humidity", "Rainfall", "WindSpeed"]
]

# Save the dataset
final_df.to_csv("weather_data.csv", index=False)

print("\nHistorical dataset downloaded successfully!")
print("Total records:", len(final_df))
print("Start:", final_df["Date"].min())
print("End:", final_df["Date"].max())
print(final_df["City"].value_counts())
