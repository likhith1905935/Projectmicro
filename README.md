# 🌦️ Weather Data Analytics and Prediction System

## 📌 Project Overview

The **Weather Data Analytics and Prediction System** is a Python-based data analytics project developed using Streamlit. It analyzes historical weather data from multiple Indian cities and presents meaningful insights through interactive visualizations and a user-friendly dashboard.

The project focuses on analyzing weather parameters such as temperature, rainfall, humidity, and wind speed. It also uses Machine Learning techniques to estimate future weather trends based on historical data.

## 🎯 Objectives

- Analyze historical weather conditions across different cities.
- Understand temperature, rainfall, humidity, and wind speed patterns.
- Visualize weather trends using interactive graphs and charts.
- Compare weather conditions between different cities.
- Apply Machine Learning for future weather trend estimation.
- Develop an interactive dashboard for easy data exploration.

## 🛠️ Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical operations
- **Scikit-learn** – Machine Learning
- **Ridge Regression** – Predictive modelling
- **Plotly** – Interactive data visualizations
- **Streamlit** – Dashboard development
- **Open-Meteo API** – Historical weather data collection
- **VS Code** – Development environment

## 📊 Dataset Description

The project uses approximately three years of historical weather data collected for three Indian cities:

- Bengaluru
- Chennai
- Mumbai

### Dataset Features

| Column | Description |
|---|---|
| Date | Date of weather observation |
| City | Name of the city |
| Temperature | Daily temperature |
| Humidity | Humidity percentage |
| Rainfall | Daily rainfall |
| WindSpeed | Wind speed |

The dataset is stored in `weather_data.csv`.

## 📈 Dashboard Features

### 1. Temperature Analysis
Analyzes temperature variations and trends over time.

### 2. Rainfall Analysis
Examines rainfall patterns and variations across different cities.

### 3. Humidity Analysis
Studies humidity levels and their changes over time.

### 4. Wind Speed Analysis
Visualizes wind speed patterns and comparisons.

### 5. Temperature vs Humidity
Explores the relationship between temperature and humidity.

### 6. City Comparison
Allows users to compare weather conditions across selected cities.

### 7. Interactive Data Visualization
Displays charts, graphs, summary statistics, and weather insights.

### 8. Machine Learning Predictions
Uses Ridge Regression to estimate future weather trends based on historical patterns, including monthly, yearly, and seasonal analysis.

## 🤖 Machine Learning Approach

The project uses **Ridge Regression**, a supervised Machine Learning algorithm, to model relationships between historical weather patterns and time-based features.

The prediction component helps explore possible future trends using historical data.

*Note: Long-term predictions are statistical estimates and should not be treated as exact weather forecasts.*

## 📁 Project Structure

```text
WEATHER_DATA_ANALYSIS/
│
├── app.py
├── app_backup.py
├── create_dataset.py
├── fetch_weather.py
├── weather_data.csv
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### Step 2: Open the Project Folder

```bash
cd WEATHER_DATA_ANALYSIS
```

### Step 3: Install Required Libraries

```bash
python -m pip install streamlit pandas numpy scikit-learn plotly requests
```

### Step 4: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### Step 5: Open the Dashboard

Open the following URL in your browser:

```text
http://localhost:8501
```

## 💡 Advantages

- User-friendly interactive dashboard.
- Easy visualization of historical weather patterns.
- Supports comparison between multiple cities.
- Uses Machine Learning for trend estimation.
- Helps understand weather data through graphical representation.
- Combines Data Analytics, visualization, and predictive modelling.

## 🚀 Future Enhancements

- Integrate real-time weather updates.
- Improve prediction accuracy using additional historical data.
- Explore advanced Machine Learning models.
- Add more cities and weather parameters.
- Develop weather alerts and notifications.
- Deploy the application online.

## 🎓 Project Information

**Project Title:** Weather Data Analytics and Prediction System

**Domain:** Data Analytics and Machine Learning

**Programming Language:** Python

**Framework:** Streamlit

**Project Type:** Engineering Mini Project

---

## 👨‍💻 Conclusion

The Weather Data Analytics and Prediction System demonstrates how Python, Data Analytics, interactive visualization, and Machine Learning can be combined to understand historical weather patterns and estimate future trends. The project provides an interactive platform for exploring weather information and gaining meaningful insights from data.
