"""
Retail Sales Forecasting — PDF Report Generator
Run: python generate_report.py
Output: Retail_Sales_Forecasting_Report.pdf
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, classification_report, confusion_matrix)
from fpdf import FPDF
import os, tempfile, warnings
warnings.filterwarnings("ignore")

# ── Settings ──────────────────────────────────────────────────────────────────────
THRESHOLD = 500
TEST_SIZE = 0.20
FORECAST_MONTHS = 6
COLORS = {'violet': '#7c3aed', 'amber': '#f59e0b', 'teal': '#14b8a6',
          'rose': '#f43f5e', 'emerald': '#10b981', 'indigo': '#4338ca',
          'slate': '#475569', 'bg': '#f8f7ff'}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.edgecolor': '#d1d5db', 'axes.grid': True, 'grid.color': '#f3f4f6'
})

# ── Load & Preprocess ────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("train.csv")
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
df['Ship Date']  = pd.to_datetime(df['Ship Date'],  dayfirst=True)
df['Year']       = df['Order Date'].dt.year
df['Month']      = df['Order Date'].dt.month
df['Quarter']    = df['Order Date'].dt.quarter
df['DayOfWeek']  = df['Order Date'].dt.dayofweek
df['ShipDelay']  = (df['Ship Date'] - df['Order Date']).dt.days

CAT_COLS = ['Category','Sub-Category','Region','Segment','Ship Mode','State']
FEATS = ['Year','Month','Quarter','DayOfWeek','ShipDelay',
         'Category_enc','Sub-Category_enc','Region_enc',
         'Segment_enc','Ship Mode_enc','State_enc']

d = df.copy()
for c in CAT_COLS:
    le = LabelEncoder()
    d[c+'_enc'] = le.fit_transform(d[c].astype(str))

X = d[FEATS]; y = d['Sales']
sc = StandardScaler()
X_scaled = pd.DataFrame(sc.fit_transform(X), columns=FEATS, index=X.index)
X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=TEST_SIZE, random_state=42)

y_cls = (d['Sales'] >= THRESHOLD).astype(int)
X_cls_scaled = pd.DataFrame(sc.fit_transform(X), columns=FEATS, index=X.index)
Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(X_cls_scaled, y_cls, test_size=TEST_SIZE, random_state=42)

# ── Train Models ──────────────────────────────────────────────────────────────────
print("Training models...")
lr = LinearRegression().fit(X_tr, y_tr)
logr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced').fit(Xl_tr, yl_tr)

yp = lr.predict(X_te)
mae = mean_absolute_error(y_te, yp)
rmse = np.sqrt(mean_squared_error(y_te, yp))
r2 = r2_score(y_te, yp)

yl_pr = logr.predict(Xl_te)
acc = accuracy_score(yl_te, yl_pr)
report = classification_report(yl_te, yl_pr, output_dict=True, zero_division=0)

# ── Forecast ──────────────────────────────────────────────────────────────────────
mdf = df.groupby(['Year','Month'])['Sales'].sum().reset_index().sort_values(['Year','Month'])
mdf['Period'] = pd.to_datetime(mdf[['Year','Month']].assign(day=1))
mdf['Period_num'] = np.arange(len(mdf))
trend = LinearRegression().fit(mdf[['Period_num']], mdf['Sales'])
last_n = mdf['Period_num'].max()
last_dt = mdf['Period'].max()
fut_n = np.arange(last_n+1, last_n+FORECAST_MONTHS+1)
fut_dt = pd.date_range(start=last_dt + pd.DateOffset(months=1), periods=FORECAST_MONTHS, freq='MS')
fut_s = np.maximum(trend.predict(fut_n.reshape(-1,1)), 0)
trend_r2 = r2_score(mdf['Sales'], trend.predict(mdf[['Period_num']]))

# ── Generate Charts ───────────────────────────────────────────────────────────────
tmpdir = tempfile.mkdtemp()
print(f"Saving charts to {tmpdir}")

def save(fig, name):
    path = os.path.join(tmpdir, name)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path

# Chart 1: Monthly Sales Trend
fig, ax = plt.subplots(figsize=(8, 3))
ax.fill_between(mdf['Period'], mdf['Sales'], alpha=0.1, color=COLORS['violet'])
ax.plot(mdf['Period'], mdf['Sales'], color=COLORS['violet'], linewidth=2)
ax.set_ylabel('Sales ($)')
ax.set_title('Monthly Sales Trend (2015–2018)', fontweight='bold', fontsize=12)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
chart1 = save(fig, 'monthly_trend.png')

# Chart 2: Category Sales
fig, ax = plt.subplots(figsize=(4, 3))
cat = df.groupby('Category')['Sales'].sum().sort_values(ascending=True)
bars = ax.barh(cat.index, cat.values, color=[COLORS['violet'], COLORS['amber'], COLORS['teal']])
ax.set_title('Sales by Category', fontweight='bold', fontsize=11)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
chart2 = save(fig, 'category_sales.png')

# Chart 3: Region Sales Pie
fig, ax = plt.subplots(figsize=(4, 3))
reg = df.groupby('Region')['Sales'].sum()
colors_pie = [COLORS['violet'], COLORS['amber'], COLORS['teal'], COLORS['rose']]
ax.pie(reg.values, labels=reg.index, colors=colors_pie, autopct='%1.1f%%',
       wedgeprops=dict(width=0.5), textprops=dict(fontsize=9))
ax.set_title('Sales by Region', fontweight='bold', fontsize=11)
chart3 = save(fig, 'region_sales.png')

# Chart 4: Actual vs Predicted (Linear Regression)
fig, ax = plt.subplots(figsize=(4, 3.5))
np.random.seed(42)
idx = np.random.choice(len(y_te), min(300, len(y_te)), replace=False)
ax.scatter(y_te.values[idx], yp[idx], alpha=0.4, s=12, color=COLORS['violet'])
mx = max(y_te.values[idx].max(), yp[idx].max())
ax.plot([0, mx], [0, mx], '--', color=COLORS['rose'], linewidth=1.5, label='Perfect Fit')
ax.set_xlabel('Actual Sales ($)')
ax.set_ylabel('Predicted Sales ($)')
ax.set_title('Actual vs Predicted (Linear Reg.)', fontweight='bold', fontsize=11)
ax.legend(fontsize=9)
chart4 = save(fig, 'actual_vs_predicted.png')

# Chart 5: Confusion Matrix
fig, ax = plt.subplots(figsize=(4, 3.5))
cm = confusion_matrix(yl_te, yl_pr)
im = ax.imshow(cm, cmap='Purples', aspect='auto')
ax.set_xticks([0,1]); ax.set_xticklabels(['Predicted Low','Predicted High'])
ax.set_yticks([0,1]); ax.set_yticklabels(['Actual Low','Actual High'])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i,j]), ha='center', va='center', fontsize=14, fontweight='bold',
                color='white' if cm[i,j] > cm.max()/2 else '#1e1b4b')
ax.set_title('Confusion Matrix (Logistic Reg.)', fontweight='bold', fontsize=11)
chart5 = save(fig, 'confusion_matrix.png')

# Chart 6: Forecast
fig, ax = plt.subplots(figsize=(8, 3))
ax.fill_between(mdf['Period'], mdf['Sales'], alpha=0.06, color=COLORS['violet'])
ax.plot(mdf['Period'], mdf['Sales'], color=COLORS['violet'], linewidth=2, label='Historical')
ax.plot(fut_dt, fut_s, '--o', color=COLORS['amber'], linewidth=2, markersize=6, label='Forecast')
ax.axvline(x=last_dt, linestyle=':', color='#d1d5db', label='Forecast Start')
ax.set_ylabel('Monthly Sales ($)')
ax.set_title(f'Sales Forecast ({FORECAST_MONTHS} Months Ahead)', fontweight='bold', fontsize=12)
ax.legend(fontsize=9)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
chart6 = save(fig, 'forecast.png')

# Chart 7: YoY Growth
fig, ax = plt.subplots(figsize=(4, 3))
yearly = df.groupby('Year')['Sales'].sum()
bars = ax.bar(yearly.index.astype(str), yearly.values,
              color=[COLORS['violet'], COLORS['amber'], COLORS['teal'], COLORS['rose']])
for bar, val in zip(bars, yearly.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5000,
            f'${val:,.0f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
ax.set_title('Yearly Sales', fontweight='bold', fontsize=11)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
chart7 = save(fig, 'yearly_sales.png')

# Chart 8: Feature Coefficients
fig, ax = plt.subplots(figsize=(5, 3.5))
coef_df = pd.Series(lr.coef_, index=FEATS).sort_values()
colors_coef = ['#f43f5e' if v < 0 else '#10b981' for v in coef_df.values]
ax.barh(coef_df.index, coef_df.values, color=colors_coef)
ax.set_title('Feature Coefficients (Linear Reg.)', fontweight='bold', fontsize=11)
ax.set_xlabel('Coefficient Value')
chart8 = save(fig, 'feature_coefficients.png')

# ── Build PDF ─────────────────────────────────────────────────────────────────────
print("Building PDF...")

class ReportPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font('Helvetica', 'I', 8)
            self.set_text_color(150, 150, 150)
            self.cell(0, 8, 'RetailIQ · Retail Sales Forecasting Report', align='L')
            self.cell(0, 8, f'Page {self.page_no()}', align='R', new_x="LMARGIN", new_y="NEXT")
            self.line(10, 14, 200, 14)
            self.ln(4)

    def section_title(self, title):
        self.set_font('Helvetica', 'B', 14)
        self.set_text_color(30, 27, 75)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(139, 92, 246)
        self.line(10, self.get_y(), 60, self.get_y())
        self.ln(6)

    def body_text(self, text):
        self.set_font('Helvetica', '', 10)
        self.set_text_color(71, 85, 105)
        self.multi_cell(0, 5.5, text)
        self.ln(3)

    def metric_row(self, metrics):
        col_w = 190 / len(metrics)
        self.set_font('Helvetica', 'B', 16)
        self.set_text_color(30, 27, 75)
        for label, value in metrics:
            self.cell(col_w, 8, str(value), align='C')
        self.ln()
        self.set_font('Helvetica', '', 8)
        self.set_text_color(150, 150, 150)
        for label, value in metrics:
            self.cell(col_w, 5, label, align='C')
        self.ln(8)

    def add_chart(self, path, w=180):
        x = (210 - w) / 2
        self.image(path, x=x, w=w)
        self.ln(5)

pdf = ReportPDF()
pdf.set_auto_page_break(auto=True, margin=20)

# ── Title Page ────────────────────────────────────────────────────────────────────
pdf.add_page()
pdf.ln(50)
pdf.set_font('Helvetica', 'B', 28)
pdf.set_text_color(30, 27, 75)
pdf.cell(0, 14, 'RetailIQ', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.set_font('Helvetica', '', 14)
pdf.set_text_color(139, 92, 246)
pdf.cell(0, 10, 'Retail Sales Forecasting Report', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.ln(10)
pdf.set_draw_color(139, 92, 246)
pdf.line(70, pdf.get_y(), 140, pdf.get_y())
pdf.ln(15)
pdf.set_font('Helvetica', '', 11)
pdf.set_text_color(100, 116, 139)
pdf.cell(0, 7, 'Problem Statement 10 · Business Analytics · Mini Hackathon', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.cell(0, 7, f'Dataset: 9,800 Retail Orders (2015-2018)', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.cell(0, 7, f'Models: Linear Regression & Logistic Regression', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.ln(40)
pdf.set_font('Helvetica', 'I', 9)
pdf.set_text_color(150, 150, 150)
pdf.cell(0, 7, f'Generated automatically by RetailIQ', align='C', new_x="LMARGIN", new_y="NEXT")

# ── Executive Summary ─────────────────────────────────────────────────────────────
pdf.add_page()
pdf.section_title('1. Executive Summary')
pdf.body_text(
    f'This report presents a comprehensive analysis of retail sales data spanning 2015-2018, '
    f'covering {len(df):,} transactions across 3 product categories and 4 geographic regions. '
    f'Total revenue across the period was ${df["Sales"].sum():,.0f} with an average order value of ${df["Sales"].mean():.0f}.\n\n'
    f'Two machine learning models were developed:\n'
    f'  - Linear Regression for continuous sales prediction (MAE: ${mae:.0f}, R2: {r2:.4f})\n'
    f'  - Logistic Regression for high/low value classification (Accuracy: {acc*100:.1f}%)\n\n'
    f'A 6-month sales forecast projects continued growth with an estimated monthly slope of ${trend.coef_[0]:,.0f}.'
)

# ── KPI Overview ──────────────────────────────────────────────────────────────────
pdf.section_title('2. Key Performance Indicators')
pdf.metric_row([
    ('Total Records', f'{len(df):,}'),
    ('Total Sales', f'${df["Sales"].sum():,.0f}'),
    ('Avg Order', f'${df["Sales"].mean():.0f}'),
    ('High-Value', f'{int((df["Sales"]>=THRESHOLD).sum()):,}')
])

# ── EDA ───────────────────────────────────────────────────────────────────────────
pdf.section_title('3. Exploratory Data Analysis')
pdf.body_text('Monthly sales show seasonal patterns with Q4 consistently being the peak period. '
              'Technology leads in average order value while Office Supplies has the most transactions.')
pdf.add_chart(chart1, w=175)
pdf.add_chart(chart7, w=90)
pdf.add_page()
pdf.section_title('3. Exploratory Data Analysis (continued)')
pdf.add_chart(chart2, w=100)
pdf.add_chart(chart3, w=100)

# ── Linear Regression ─────────────────────────────────────────────────────────────
pdf.add_page()
pdf.section_title('4. Linear Regression Results')
pdf.body_text(
    f'A Linear Regression model was trained on {len(X_tr):,} samples and tested on {len(X_te):,} samples. '
    f'Features include temporal attributes (Year, Month, Quarter, DayOfWeek), shipping delay, '
    f'and encoded categorical variables (Category, Sub-Category, Region, Segment, Ship Mode, State).\n\n'
    f'All features were standardized using StandardScaler for stable coefficient estimation.'
)
pdf.metric_row([
    ('MAE', f'${mae:.0f}'),
    ('RMSE', f'${rmse:.0f}'),
    ('R-squared', f'{r2:.4f}'),
    ('Train Size', f'{len(X_tr):,}'),
    ('Test Size', f'{len(X_te):,}')
])
pdf.add_chart(chart4, w=100)
pdf.add_chart(chart8, w=110)
pdf.body_text(
    f'Note: With only categorical features available (no Quantity, Discount, or Profit columns), '
    f'the R-squared value ({r2:.4f}) reflects limitations of predicting Sales from metadata alone. '
    f'Adding transactional features would significantly improve performance.'
)

# ── Logistic Regression ───────────────────────────────────────────────────────────
pdf.add_page()
pdf.section_title('5. Logistic Regression Results')
p1_val = report.get('1', {}).get('precision', 0)
r1_val = report.get('1', {}).get('recall', 0)
f1_val = report.get('1', {}).get('f1-score', 0)
pdf.body_text(
    f'A Logistic Regression classifier was trained to identify High-Value orders (Sales >= ${THRESHOLD}). '
    f'Class imbalance was addressed using class_weight="balanced" to prevent the model from '
    f'defaulting to majority-class predictions.\n\n'
    f'The dataset contains {int((df["Sales"]>=THRESHOLD).sum()):,} high-value orders '
    f'({(df["Sales"]>=THRESHOLD).mean()*100:.1f}% of total).'
)
pdf.metric_row([
    ('Accuracy', f'{acc*100:.1f}%'),
    ('Precision', f'{p1_val:.2f}'),
    ('Recall', f'{r1_val:.2f}'),
    ('F1 Score', f'{f1_val:.2f}')
])
pdf.add_chart(chart5, w=100)
pdf.body_text(
    f'The balanced class weights ensure the model actively identifies both High and Low value orders, '
    f'rather than trivially predicting all orders as Low Value.'
)

# ── Forecast ──────────────────────────────────────────────────────────────────────
pdf.add_page()
pdf.section_title('6. Sales Forecast')
pdf.body_text(
    f'A linear trend model was fitted on monthly aggregated sales to forecast the next '
    f'{FORECAST_MONTHS} months. The trend explains {trend_r2*100:.1f}% of monthly sales variation '
    f'with a slope of ${trend.coef_[0]:,.0f} per month.'
)
pdf.add_chart(chart6, w=175)
pdf.ln(3)
pdf.set_font('Helvetica', 'B', 10)
pdf.set_text_color(30, 27, 75)
pdf.cell(95, 7, 'Month', border=1, align='C')
pdf.cell(95, 7, 'Forecasted Sales', border=1, align='C')
pdf.ln()
pdf.set_font('Helvetica', '', 10)
pdf.set_text_color(71, 85, 105)
for dt, s in zip(fut_dt, fut_s):
    pdf.cell(95, 6, dt.strftime('%B %Y'), border=1, align='C')
    pdf.cell(95, 6, f'${s:,.0f}', border=1, align='C')
    pdf.ln()

# ── Key Findings ──────────────────────────────────────────────────────────────────
pdf.add_page()
pdf.section_title('7. Key Findings & Recommendations')
findings = [
    'Technology category generates the highest average sales per order.',
    'Q4 (October-December) consistently shows peak sales across all years.',
    'West region leads in total revenue volume.',
    'Consumer segment contributes the majority of orders.',
    'Year-over-Year growth is positive, indicating healthy business expansion.',
    'Linear Regression captures limited variance due to lack of transactional features.',
    'Logistic Regression with balanced weights effectively separates High/Low value orders.',
    'Seasonal patterns suggest inventory planning should focus on Q4 preparation.',
]
for i, f in enumerate(findings, 1):
    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(8, 6, f'{i}.')
    pdf.multi_cell(175, 6, f)
    pdf.ln(1)

pdf.ln(10)
pdf.section_title('8. Recommendations')
recs = [
    'Include Quantity, Discount, and Profit features to dramatically improve model accuracy.',
    'Implement time-series models (ARIMA, Prophet) for more robust seasonal forecasting.',
    'Develop targeted marketing for Technology category during Q4 peak season.',
    'Investigate underperforming states for potential growth opportunities.',
    'Consider ensemble methods (Random Forest, XGBoost) for production deployment.',
]
for i, r in enumerate(recs, 1):
    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(8, 6, f'{i}.')
    pdf.multi_cell(175, 6, r)
    pdf.ln(1)

# ── Save ──────────────────────────────────────────────────────────────────────────
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Retail_Sales_Forecasting_Report.pdf')
pdf.output(output_path)
print(f"\n{'='*50}")
print(f"  PDF Report Generated Successfully!")
print(f"  Location: {output_path}")
print(f"{'='*50}")
