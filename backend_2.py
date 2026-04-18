from flask import Flask, jsonify, request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ─── Global State ───────────────────────────────────────────────────────────────
df_global = None
model_global = None
X_test_global = None
y_test_global = None
features_global = None

# ─── Helper: Load & Preprocess ─────────────────────────────────────────────────
def load_and_preprocess(filepath="train.csv"):
    df = pd.read_csv(filepath)
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
    df['Ship Date']  = pd.to_datetime(df['Ship Date'],  dayfirst=True)
    df['Year']       = df['Order Date'].dt.year
    df['Month']      = df['Order Date'].dt.month
    df['Quarter']    = df['Order Date'].dt.quarter
    df['DayOfWeek']  = df['Order Date'].dt.dayofweek
    df['ShipDelay']  = (df['Ship Date'] - df['Order Date']).dt.days
    return df

def encode_features(df):
    df_enc = df.copy()
    le = LabelEncoder()
    cat_cols = ['Category', 'Sub-Category', 'Region', 'Segment', 'Ship Mode', 'State']
    for col in cat_cols:
        df_enc[col + '_enc'] = le.fit_transform(df_enc[col].astype(str))
    features = [
        'Year', 'Month', 'Quarter', 'DayOfWeek', 'ShipDelay',
        'Category_enc', 'Sub-Category_enc', 'Region_enc',
        'Segment_enc', 'Ship Mode_enc', 'State_enc'
    ]
    return df_enc[features], df_enc['Sales'], features

# ─── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "project": "Retail Sales Forecasting System",
        "problem_statement": 10,
        "domain": "Business Analytics",
        "endpoints": [
            "GET  /api/data/load",
            "GET  /api/data/summary",
            "GET  /api/data/monthly-sales",
            "GET  /api/data/category-sales",
            "GET  /api/data/region-sales",
            "POST /api/model/train",
            "POST /api/model/predict",
            "GET  /api/model/forecast"
        ]
    })

# ── Load Dataset ────────────────────────────────────────────────────────────────
@app.route('/api/data/load', methods=['GET'])
def load_data():
    global df_global
    try:
        df_global = load_and_preprocess("train.csv")
        return jsonify({
            "status": "success",
            "rows": len(df_global),
            "columns": list(df_global.columns),
            "message": "Dataset loaded successfully"
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ── Dataset Summary ─────────────────────────────────────────────────────────────
@app.route('/api/data/summary', methods=['GET'])
def data_summary():
    global df_global
    if df_global is None:
        return jsonify({"error": "Dataset not loaded. Call /api/data/load first"}), 400
    return jsonify({
        "total_records":    int(len(df_global)),
        "total_sales":      round(float(df_global['Sales'].sum()), 2),
        "avg_sales":        round(float(df_global['Sales'].mean()), 2),
        "min_sales":        round(float(df_global['Sales'].min()), 2),
        "max_sales":        round(float(df_global['Sales'].max()), 2),
        "unique_customers": int(df_global['Customer ID'].nunique()),
        "unique_products":  int(df_global['Product ID'].nunique()),
        "categories":       list(df_global['Category'].unique()),
        "regions":          list(df_global['Region'].unique()),
        "segments":         list(df_global['Segment'].unique()),
        "year_range":       [int(df_global['Year'].min()), int(df_global['Year'].max())]
    })

# ── Monthly Sales ───────────────────────────────────────────────────────────────
@app.route('/api/data/monthly-sales', methods=['GET'])
def monthly_sales():
    global df_global
    if df_global is None:
        return jsonify({"error": "Dataset not loaded. Call /api/data/load first"}), 400
    monthly = (df_global.groupby(['Year', 'Month'])['Sales']
                        .sum()
                        .reset_index()
                        .rename(columns={'Sales': 'total_sales'}))
    monthly['total_sales'] = monthly['total_sales'].round(2)
    return jsonify(monthly.to_dict(orient='records'))

# ── Category Sales ──────────────────────────────────────────────────────────────
@app.route('/api/data/category-sales', methods=['GET'])
def category_sales():
    global df_global
    if df_global is None:
        return jsonify({"error": "Dataset not loaded. Call /api/data/load first"}), 400
    cat = (df_global.groupby('Category')['Sales']
                    .agg(['sum', 'mean', 'count'])
                    .reset_index()
                    .rename(columns={'sum': 'total_sales', 'mean': 'avg_sales', 'count': 'orders'}))
    cat['total_sales'] = cat['total_sales'].round(2)
    cat['avg_sales']   = cat['avg_sales'].round(2)
    return jsonify(cat.to_dict(orient='records'))

# ── Region Sales ────────────────────────────────────────────────────────────────
@app.route('/api/data/region-sales', methods=['GET'])
def region_sales():
    global df_global
    if df_global is None:
        return jsonify({"error": "Dataset not loaded. Call /api/data/load first"}), 400
    reg = (df_global.groupby('Region')['Sales']
                    .agg(['sum', 'mean', 'count'])
                    .reset_index()
                    .rename(columns={'sum': 'total_sales', 'mean': 'avg_sales', 'count': 'orders'}))
    reg['total_sales'] = reg['total_sales'].round(2)
    reg['avg_sales']   = reg['avg_sales'].round(2)
    return jsonify(reg.to_dict(orient='records'))

# ── Train Model ─────────────────────────────────────────────────────────────────
@app.route('/api/model/train', methods=['POST'])
def train_model():
    global df_global, model_global, X_test_global, y_test_global, features_global
    if df_global is None:
        return jsonify({"error": "Dataset not loaded. Call /api/data/load first"}), 400

    body       = request.get_json(silent=True) or {}
    model_name = body.get("model", "random_forest")       # random_forest | gradient_boosting | linear_regression
    test_size  = float(body.get("test_size", 0.2))
    n_est      = int(body.get("n_estimators", 100))

    X, y, features = encode_features(df_global)
    features_global = features
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    X_test_global = X_test
    y_test_global = y_test

    if model_name == "random_forest":
        model = RandomForestRegressor(n_estimators=n_est, random_state=42, n_jobs=-1)
    elif model_name == "gradient_boosting":
        model = GradientBoostingRegressor(n_estimators=n_est, random_state=42)
    else:
        model = LinearRegression()

    model.fit(X_train, y_train)
    model_global = model

    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    feature_importance = {}
    if hasattr(model, 'feature_importances_'):
        feature_importance = dict(zip(features, [round(float(v), 4) for v in model.feature_importances_]))

    return jsonify({
        "status":        "success",
        "model":         model_name,
        "train_samples": len(X_train),
        "test_samples":  len(X_test),
        "metrics": {
            "MAE":  round(mae, 2),
            "RMSE": round(rmse, 2),
            "R2":   round(r2, 4)
        },
        "feature_importance": feature_importance
    })

# ── Predict (single record) ─────────────────────────────────────────────────────
@app.route('/api/model/predict', methods=['POST'])
def predict():
    global model_global
    if model_global is None:
        return jsonify({"error": "Model not trained. Call /api/model/train first"}), 400

    body = request.get_json(silent=True) or {}
    # Expected fields (all optional, defaults provided)
    record = {
        'Year':             int(body.get('year', 2018)),
        'Month':            int(body.get('month', 11)),
        'Quarter':          int(body.get('quarter', 4)),
        'DayOfWeek':        int(body.get('day_of_week', 2)),
        'ShipDelay':        int(body.get('ship_delay', 4)),
        'Category_enc':     int(body.get('category_enc', 2)),        # 0=Furniture,1=OfficeSupplies,2=Technology
        'Sub-Category_enc': int(body.get('subcategory_enc', 8)),
        'Region_enc':       int(body.get('region_enc', 3)),          # 0=Central,1=East,2=South,3=West
        'Segment_enc':      int(body.get('segment_enc', 0)),         # 0=Consumer,1=Corporate,2=HomeOffice
        'Ship Mode_enc':    int(body.get('ship_mode_enc', 1)),
        'State_enc':        int(body.get('state_enc', 5)),
    }
    X_input = pd.DataFrame([record])
    prediction = model_global.predict(X_input)[0]
    return jsonify({
        "status":           "success",
        "input":            record,
        "predicted_sales":  round(float(prediction), 2)
    })

# ── Forecast Future Months ──────────────────────────────────────────────────────
@app.route('/api/model/forecast', methods=['GET'])
def forecast():
    global df_global
    if df_global is None:
        return jsonify({"error": "Dataset not loaded. Call /api/data/load first"}), 400

    months_ahead = int(request.args.get('months', 6))

    monthly = (df_global.groupby(['Year', 'Month'])['Sales']
                        .sum()
                        .reset_index()
                        .sort_values(['Year', 'Month']))
    monthly['Period_num'] = np.arange(len(monthly))

    trend = LinearRegression()
    trend.fit(monthly[['Period_num']], monthly['Sales'])

    last_num  = monthly['Period_num'].max()
    last_year = int(monthly['Year'].iloc[-1])
    last_month= int(monthly['Month'].iloc[-1])

    forecast_data = []
    year, month = last_year, last_month
    for i in range(1, months_ahead + 1):
        month += 1
        if month > 12:
            month = 1
            year += 1
        pred_sales = max(0, float(trend.predict([[last_num + i]])[0]))
        forecast_data.append({
            "year":            year,
            "month":           month,
            "forecasted_sales": round(pred_sales, 2)
        })

    return jsonify({
        "status":        "success",
        "months_ahead":  months_ahead,
        "forecast":      forecast_data
    })

# ── Run ─────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("  Retail Sales Forecasting - Flask Backend")
    print("  Problem Statement 10 | Business Analytics")
    print("  Running on http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)
