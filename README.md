# 📈 Retail Sales Forecasting System

**Problem Statement 10** | Business Analytics | Mini Hackathon

## Overview
A machine learning web application that forecasts retail sales using historical order data.
Built with Python, Streamlit, and scikit-learn.

## Features
- 📊 Interactive Exploratory Data Analysis (EDA)
- 🤖 Multiple ML Models (Random Forest, Gradient Boosting, Linear Regression)
- 📈 Future Sales Forecasting
- 🏆 Model Comparison Dashboard
- 📋 Auto-generated Project Report

## Dataset
- **Retail Sales Dataset** (train.csv)
- 9,800 records | 18 features
- Date range: 2015–2018
- Target: Sales (continuous)

## Tech Stack
- **Frontend + Backend**: Python / Streamlit
- **ML**: scikit-learn (RandomForestRegressor, GradientBoostingRegressor, LinearRegression)
- **Visualization**: Plotly, Matplotlib, Seaborn

## Models Used
| Model | Purpose |
|-------|---------|
| Random Forest | Primary prediction model |
| Gradient Boosting | Ensemble boosting approach |
| Linear Regression | Baseline + trend forecasting |

## How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Evaluation Metrics
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)  
- **R² Score**

## Key Findings
- Technology category → highest avg sales per order
- Q4 (Oct–Dec) → peak sales season across all years
- West region → leads in total sales volume
- Random Forest → best R² score among all models

## Project Structure
```
├── app.py              # Main Streamlit application
├── train.csv           # Dataset
├── requirements.txt    # Dependencies
└── README.md           # This file
```

## Team
Mini Hackathon Submission | JSPM Tathawade | CSBS
