import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix
)
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="RetailIQ · Sales Forecasting", page_icon="⚡", layout="wide")

# ── NEW COLOR SCHEME: Violet & Amber Premium ─────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }

[data-testid="stSidebar"] { background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%); }
[data-testid="stSidebar"] * { color: #e0e7ff !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label {
    color: #a5b4fc !important; font-size: 0.78rem !important;
    text-transform: uppercase; letter-spacing: 0.05em; }
[data-testid="stSidebar"] hr { border-color: #3730a3 !important; }

.main .block-container { padding: 2rem 2.5rem; max-width: 1220px; }

.hero { background: linear-gradient(135deg, #312e81 0%, #1e1b4b 50%, #4c1d95 100%);
    border-radius: 18px; padding: 2.2rem 2.5rem; margin-bottom: 2rem;
    border: 1px solid #4338ca; box-shadow: 0 8px 32px rgba(99,102,241,0.15); }
.hero-title { font-size: 2.1rem; font-weight: 700; color: #f5f3ff; margin: 0; letter-spacing: -0.02em; }
.hero-title span { background: linear-gradient(135deg, #a78bfa, #f59e0b); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero-sub { font-size: 0.9rem; color: #a5b4fc; margin-top: 0.4rem; }
.tag { display: inline-block; background: rgba(139,92,246,0.18); color: #c4b5fd;
    font-size: 0.72rem; font-weight: 600; padding: 4px 12px;
    border-radius: 999px; margin-right: 6px; letter-spacing: 0.04em;
    text-transform: uppercase; border: 1px solid rgba(139,92,246,0.3); }

.kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }
.kpi { background: #fefefe; border: 1px solid #e5e7eb; border-radius: 14px;
    padding: 1.3rem 1.5rem; transition: transform 0.2s ease, box-shadow 0.2s ease; }
.kpi:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(0,0,0,0.06); }
.kpi-label { font-size: 0.72rem; font-weight: 600; color: #9ca3af;
    text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.5rem; }
.kpi-value { font-size: 1.6rem; font-weight: 700; color: #1e1b4b; line-height: 1; }
.kpi-sub { font-size: 0.75rem; color: #6b7280; margin-top: 0.3rem; }
.kpi-a { border-top: 3px solid #8b5cf6; }
.kpi-b { border-top: 3px solid #f59e0b; }
.kpi-c { border-top: 3px solid #14b8a6; }
.kpi-d { border-top: 3px solid #f43f5e; }

.sec-head { font-size: 1rem; font-weight: 600; color: #1e1b4b;
    margin-bottom: 0.8rem; display: flex; align-items: center; gap: 8px; }
.sec-dot { width: 8px; height: 8px; border-radius: 50%; background: linear-gradient(135deg, #8b5cf6, #f59e0b); display: inline-block; }

.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.mpill { background: #faf5ff; border: 1px solid #e9d5ff; border-radius: 12px;
    padding: 1rem 1.5rem; min-width: 120px; text-align: center;
    transition: transform 0.2s ease; }
.mpill:hover { transform: translateY(-2px); box-shadow: 0 4px 16px rgba(139,92,246,0.1); }
.mpill-val { font-size: 1.4rem; font-weight: 700; color: #1e1b4b; }
.mpill-label { font-size: 0.7rem; color: #7c3aed; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.05em; margin-top: 2px; }

.stTabs [data-baseweb="tab-list"] {
    gap: 4px; background: #f5f3ff; padding: 4px; border-radius: 12px; border: none; }
.stTabs [data-baseweb="tab"] {
    border-radius: 8px; padding: 0.5rem 1.2rem; font-size: 0.85rem;
    font-weight: 500; color: #6b7280; background: transparent; border: none; }
.stTabs [aria-selected="true"] {
    background: #ffffff !important; color: #4c1d95 !important;
    box-shadow: 0 2px 8px rgba(139,92,246,0.12); font-weight: 600; }

.infobox { background: linear-gradient(135deg, #faf5ff, #f5f3ff); border-left: 3px solid #8b5cf6;
    border-radius: 0 10px 10px 0; padding: 0.9rem 1.2rem;
    font-size: 0.85rem; color: #5b21b6; margin-bottom: 1.2rem; }
.successbox { background: linear-gradient(135deg, #f0fdf4, #ecfdf5); border-left: 3px solid #10b981;
    border-radius: 0 10px 10px 0; padding: 0.9rem 1.2rem;
    font-size: 0.85rem; color: #065f46; margin-bottom: 1.2rem; }
.warnbox { background: linear-gradient(135deg, #fffbeb, #fef3c7); border-left: 3px solid #f59e0b;
    border-radius: 0 10px 10px 0; padding: 0.9rem 1.2rem;
    font-size: 0.85rem; color: #92400e; margin-bottom: 1.2rem; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚡ RetailIQ")
    st.markdown("<small style='color:#a5b4fc'>Sales Forecasting System</small>", unsafe_allow_html=True)
    st.markdown("---")
    uploaded = st.file_uploader("Upload Dataset (train.csv)", type=["csv"])
    st.markdown("---")
    st.markdown("<p style='font-size:0.72rem;text-transform:uppercase;letter-spacing:0.06em;color:#a5b4fc'>Model Settings</p>", unsafe_allow_html=True)
    test_pct   = st.slider("Test Split %", 10, 40, 20)
    threshold  = st.slider("High-Value Threshold ($)", 100, 1000, 500, step=50)
    forecast_n = st.slider("Forecast Months", 1, 12, 6)

# ── Load Data ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
    df['Ship Date']  = pd.to_datetime(df['Ship Date'],  dayfirst=True)
    df['Year']       = df['Order Date'].dt.year
    df['Month']      = df['Order Date'].dt.month
    df['Quarter']    = df['Order Date'].dt.quarter
    df['DayOfWeek']  = df['Order Date'].dt.dayofweek
    df['ShipDelay']  = (df['Ship Date'] - df['Order Date']).dt.days
    return df

if uploaded:
    df = load_data(uploaded)
else:
    try:
        df = load_data("train.csv")
    except Exception:
        st.error("Please upload train.csv from the sidebar.")
        st.stop()

# ── Hero ──────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <p class="hero-title">Retail<span>IQ</span> · Sales Forecasting</p>
  <p class="hero-sub">Problem Statement 10 · Business Analytics · Mini Hackathon</p>
  <div style="margin-top:1rem">
    <span class="tag">Linear Regression</span>
    <span class="tag">Logistic Regression</span>
    <span class="tag">Predictive Analytics</span>
    <span class="tag">Retail Sales Dataset</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── KPIs ──────────────────────────────────────────────────────────────────────────
high_c = int((df['Sales'] >= threshold).sum())
st.markdown(f"""
<div class="kpi-row">
  <div class="kpi kpi-a">
    <div class="kpi-label">Total Records</div>
    <div class="kpi-value">{len(df):,}</div>
    <div class="kpi-sub">Retail orders</div>
  </div>
  <div class="kpi kpi-b">
    <div class="kpi-label">Total Sales</div>
    <div class="kpi-value">${df['Sales'].sum():,.0f}</div>
    <div class="kpi-sub">2015 – 2018</div>
  </div>
  <div class="kpi kpi-c">
    <div class="kpi-label">Avg Order Value</div>
    <div class="kpi-value">${df['Sales'].mean():.0f}</div>
    <div class="kpi-sub">Per transaction</div>
  </div>
  <div class="kpi kpi-d">
    <div class="kpi-label">High-Value Orders</div>
    <div class="kpi-value">{high_c:,}</div>
    <div class="kpi-sub">Sales &ge; ${threshold}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Feature Engineering ───────────────────────────────────────────────────────────
CAT_COLS = ['Category','Sub-Category','Region','Segment','Ship Mode','State']

@st.cache_data
def prepare_regression(df, tsize):
    d = df.copy()
    encoders_map = {}
    for c in CAT_COLS:
        le = LabelEncoder()
        d[c + '_enc'] = le.fit_transform(d[c].astype(str))
        encoders_map[c] = dict(zip(le.classes_, le.transform(le.classes_)))
    feats = ['Year','Month','Quarter','DayOfWeek','ShipDelay',
             'Category_enc','Sub-Category_enc','Region_enc',
             'Segment_enc','Ship Mode_enc','State_enc']
    X = d[feats]
    y = d['Sales']
    sc = StandardScaler()
    X_scaled = pd.DataFrame(sc.fit_transform(X), columns=feats, index=X.index)
    Xtr, Xte, ytr, yte = train_test_split(X_scaled, y, test_size=tsize/100, random_state=42)
    return Xtr, Xte, ytr, yte, feats, sc

@st.cache_data
def prepare_classification(df, tsize, thresh):
    d = df.copy()
    for c in CAT_COLS:
        le = LabelEncoder()
        d[c + '_enc'] = le.fit_transform(d[c].astype(str))
    feats = ['Year','Month','Quarter','DayOfWeek','ShipDelay',
             'Category_enc','Sub-Category_enc','Region_enc',
             'Segment_enc','Ship Mode_enc','State_enc']
    X = d[feats]
    y = (d['Sales'] >= thresh).astype(int)
    sc = StandardScaler()
    X_scaled = pd.DataFrame(sc.fit_transform(X), columns=feats, index=X.index)
    return train_test_split(X_scaled, y, test_size=tsize/100, random_state=42)

X_tr, X_te, y_tr, y_te, feats, scaler = prepare_regression(df, test_pct)
Xl_tr, Xl_te, yl_tr, yl_te = prepare_classification(df, test_pct, threshold)

@st.cache_resource
def train_lr(_Xtr, _ytr):
    m = LinearRegression()
    m.fit(_Xtr, _ytr)
    return m

@st.cache_resource
def train_logr(_Xtr, _ytr):
    m = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    m.fit(_Xtr, _ytr)
    return m

lr   = train_lr(X_tr, y_tr)
logr = train_logr(Xl_tr, yl_tr)

# ── Plotly Theme ──────────────────────────────────────────────────────────────────
PLT = dict(plot_bgcolor='#fefefe', paper_bgcolor='#fefefe',
           font=dict(family='Outfit', size=12, color='#6b7280'),
           margin=dict(t=15, b=10, l=0, r=0))
AX  = dict(showgrid=True, gridcolor='#f3f4f6')
AX0 = dict(showgrid=False)
COLORS = ['#8b5cf6','#f59e0b','#14b8a6','#f43f5e','#10b981','#6366f1']

# ── Tabs ──────────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5 = st.tabs([
    "  Overview  ", "  Linear Regression  ",
    "  Logistic Regression  ", "  Deep Analysis  ", "  Forecast  "
])

# ══════════════════════ TAB 1: Overview ═══════════════════════════════════════════
with t1:
    st.markdown('<div class="sec-head"><span class="sec-dot"></span>Monthly Sales Trend</div>', unsafe_allow_html=True)
    monthly = df.groupby(['Year','Month'])['Sales'].sum().reset_index()
    monthly['Period'] = pd.to_datetime(monthly[['Year','Month']].assign(day=1))
    fig1 = px.area(monthly, x='Period', y='Sales', color_discrete_sequence=['#8b5cf6'])
    fig1.update_traces(line_width=2.5, fillcolor='rgba(139,92,246,0.08)')
    fig1.update_layout(**PLT, height=260, xaxis=dict(**AX0, title=''), yaxis=dict(**AX, title='Sales ($)'))
    st.plotly_chart(fig1, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>By Category</div>', unsafe_allow_html=True)
        cat = df.groupby('Category')['Sales'].sum().reset_index()
        fig2 = px.bar(cat, x='Category', y='Sales', color='Category', color_discrete_sequence=COLORS[:3])
        fig2.update_layout(**PLT, height=230, showlegend=False, xaxis=dict(**AX0, title=''), yaxis=dict(**AX, title=''))
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>By Region</div>', unsafe_allow_html=True)
        reg = df.groupby('Region')['Sales'].sum().reset_index()
        fig3 = px.pie(reg, values='Sales', names='Region', hole=0.55, color_discrete_sequence=COLORS[:4])
        fig3.update_layout(**PLT, height=230, legend=dict(font=dict(size=10)))
        st.plotly_chart(fig3, use_container_width=True)
    with c3:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>By Quarter</div>', unsafe_allow_html=True)
        q = df.groupby('Quarter')['Sales'].sum().reset_index()
        q['Quarter'] = 'Q' + q['Quarter'].astype(str)
        fig4 = px.bar(q, x='Quarter', y='Sales', color_discrete_sequence=['#f59e0b'])
        fig4.update_layout(**PLT, height=230, xaxis=dict(**AX0, title=''), yaxis=dict(**AX, title=''))
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown('<div class="sec-head"><span class="sec-dot"></span>Top 10 Sub-Categories</div>', unsafe_allow_html=True)
    sub = df.groupby('Sub-Category')['Sales'].sum().sort_values(ascending=True).tail(10).reset_index()
    fig5 = px.bar(sub, x='Sales', y='Sub-Category', orientation='h',
                  color='Sales', color_continuous_scale=['#ede9fe','#8b5cf6','#4c1d95'])
    fig5.update_layout(**PLT, height=300, coloraxis_showscale=False,
                       xaxis=dict(**AX, title='Total Sales ($)'), yaxis=dict(**AX0, title=''))
    st.plotly_chart(fig5, use_container_width=True)

# ══════════════════════ TAB 2: Linear Regression ═════════════════════════════════
with t2:
    st.markdown("""<div class="infobox"><b>Linear Regression</b> — Predicts exact Sales value (continuous).
    Features are StandardScaler-normalized for stable coefficient estimation. Fits y = w₁x₁ + w₂x₂ + … + b.</div>""", unsafe_allow_html=True)

    yp   = lr.predict(X_te)
    mae  = mean_absolute_error(y_te, yp)
    rmse = np.sqrt(mean_squared_error(y_te, yp))
    r2   = r2_score(y_te, yp)

    st.markdown(f"""
    <div class="metric-row">
      <div class="mpill"><div class="mpill-val">${mae:.0f}</div><div class="mpill-label">MAE</div></div>
      <div class="mpill"><div class="mpill-val">${rmse:.0f}</div><div class="mpill-label">RMSE</div></div>
      <div class="mpill"><div class="mpill-val">{r2:.4f}</div><div class="mpill-label">R² Score</div></div>
      <div class="mpill"><div class="mpill-val">{len(X_tr):,}</div><div class="mpill-label">Train</div></div>
      <div class="mpill"><div class="mpill-val">{len(X_te):,}</div><div class="mpill-label">Test</div></div>
    </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Actual vs Predicted</div>', unsafe_allow_html=True)
        np.random.seed(42)
        idx = np.random.choice(len(y_te), min(400, len(y_te)), replace=False)
        ya = y_te.values[idx]; ypa = yp[idx]
        fig_av = go.Figure()
        fig_av.add_trace(go.Scatter(x=ya, y=ypa, mode='markers',
                         marker=dict(color='#8b5cf6', opacity=0.45, size=5), name='Predictions'))
        fig_av.add_trace(go.Scatter(x=[0, ya.max()], y=[0, ya.max()],
                         mode='lines', line=dict(color='#f43f5e', dash='dash', width=1.5), name='Perfect Fit'))
        fig_av.update_layout(**PLT, height=300,
                             xaxis=dict(**AX, title='Actual ($)'), yaxis=dict(**AX, title='Predicted ($)'),
                             legend=dict(font=dict(size=11)))
        st.plotly_chart(fig_av, use_container_width=True)
    with c2:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Residuals Distribution</div>', unsafe_allow_html=True)
        res = y_te.values - yp
        fig_res = px.histogram(res[(res > -2000) & (res < 2000)], nbins=60, color_discrete_sequence=['#f59e0b'])
        fig_res.update_layout(**PLT, height=300, showlegend=False,
                              xaxis=dict(**AX0, title='Error (Actual − Predicted)'), yaxis=dict(**AX, title='Count'))
        st.plotly_chart(fig_res, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Feature Coefficients</div>', unsafe_allow_html=True)
        coef_df = pd.DataFrame({'Feature': feats, 'Coefficient': lr.coef_}).sort_values('Coefficient', key=abs, ascending=True)
        colors = ['#f43f5e' if c < 0 else '#10b981' for c in coef_df['Coefficient']]
        fig_c = go.Figure(go.Bar(x=coef_df['Coefficient'], y=coef_df['Feature'], orientation='h', marker_color=colors))
        fig_c.update_layout(**PLT, height=300, xaxis=dict(**AX, title='Coefficient'), yaxis=dict(**AX0, title=''))
        st.plotly_chart(fig_c, use_container_width=True)
    with c2:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Prediction Error by Segment</div>', unsafe_allow_html=True)
        err_df = df.loc[y_te.index].copy()
        err_df['Abs_Error'] = np.abs(y_te.values - yp)
        seg_err = err_df.groupby('Segment')['Abs_Error'].mean().reset_index()
        fig_se = px.bar(seg_err, x='Segment', y='Abs_Error', color='Segment', color_discrete_sequence=COLORS[:3])
        fig_se.update_layout(**PLT, height=300, showlegend=False,
                             xaxis=dict(**AX0, title=''), yaxis=dict(**AX, title='Mean Absolute Error ($)'))
        st.plotly_chart(fig_se, use_container_width=True)

    st.markdown(f"""<div class="successbox">
    <b>Interpretation:</b> R² = {r2:.4f} — the model captures {r2*100:.1f}% of Sales variance.
    Mean error = ${mae:.0f}. Green bars = positive coefficients (increase Sales); Red = negative (decrease Sales).
    Note: With only categorical features (no Quantity/Discount in this dataset), R² is limited.
    </div>""", unsafe_allow_html=True)

# ══════════════════════ TAB 3: Logistic Regression (FIXED) ═══════════════════════
with t3:
    st.markdown(f"""<div class="infobox"><b>Logistic Regression</b> — Classifies orders as
    <b>High Value</b> (Sales &ge; ${threshold}) or <b>Low Value</b> (Sales &lt; ${threshold}).
    Uses <code>class_weight='balanced'</code> to handle class imbalance correctly.</div>""", unsafe_allow_html=True)

    yl_pr  = logr.predict(Xl_te)
    yl_proba = logr.predict_proba(Xl_te)[:, 1]
    acc    = accuracy_score(yl_te, yl_pr)
    report = classification_report(yl_te, yl_pr, output_dict=True, zero_division=0)
    p0 = report.get('0', {}).get('precision', 0)
    r0 = report.get('0', {}).get('recall', 0)
    f0 = report.get('0', {}).get('f1-score', 0)
    p1 = report.get('1', {}).get('precision', 0)
    r1 = report.get('1', {}).get('recall', 0)
    f1 = report.get('1', {}).get('f1-score', 0)

    st.markdown(f"""
    <div class="metric-row">
      <div class="mpill"><div class="mpill-val">{acc*100:.1f}%</div><div class="mpill-label">Accuracy</div></div>
      <div class="mpill"><div class="mpill-val">{p1:.2f}</div><div class="mpill-label">Precision (High)</div></div>
      <div class="mpill"><div class="mpill-val">{r1:.2f}</div><div class="mpill-label">Recall (High)</div></div>
      <div class="mpill"><div class="mpill-val">{f1:.2f}</div><div class="mpill-label">F1 Score</div></div>
      <div class="mpill"><div class="mpill-val">{len(Xl_tr):,}</div><div class="mpill-label">Train</div></div>
    </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Confusion Matrix</div>', unsafe_allow_html=True)
        cm = confusion_matrix(yl_te, yl_pr)
        fig_cm = go.Figure(go.Heatmap(z=cm,
                           x=['Predicted Low', 'Predicted High'],
                           y=['Actual Low', 'Actual High'],
                           colorscale=[[0,'#f5f3ff'],[0.5,'#a78bfa'],[1,'#4c1d95']],
                           text=cm, texttemplate='%{text}', showscale=False,
                           textfont=dict(family='Outfit', size=16, color='#1e1b4b')))
        fig_cm.update_layout(**PLT, height=300)
        st.plotly_chart(fig_cm, use_container_width=True)
    with c2:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Class Performance</div>', unsafe_allow_html=True)
        perf = pd.DataFrame({'Class': ['Low Value','High Value'],
                             'Precision': [round(p0,3), round(p1,3)],
                             'Recall': [round(r0,3), round(r1,3)],
                             'F1': [round(f0,3), round(f1,3)]})
        fig_perf = px.bar(perf.melt(id_vars='Class', var_name='Metric', value_name='Score'),
                          x='Metric', y='Score', color='Class', barmode='group',
                          color_discrete_sequence=['#8b5cf6','#f59e0b'])
        fig_perf.update_layout(**PLT, height=300,
                               yaxis=dict(range=[0,1.1], **AX, title=''),
                               xaxis=dict(**AX0, title=''),
                               legend=dict(font=dict(size=11)))
        st.plotly_chart(fig_perf, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Probability Distribution</div>', unsafe_allow_html=True)
        prob_df = pd.DataFrame({'Probability': yl_proba, 'Actual': yl_te.values})
        prob_df['Label'] = prob_df['Actual'].map({0: 'Low Value', 1: 'High Value'})
        fig_prob = px.histogram(prob_df, x='Probability', color='Label', nbins=50, barmode='overlay',
                                color_discrete_sequence=['#8b5cf6','#f59e0b'], opacity=0.7)
        fig_prob.update_layout(**PLT, height=280, xaxis=dict(**AX0, title='Predicted Probability (High Value)'),
                               yaxis=dict(**AX, title='Count'), legend=dict(font=dict(size=11)))
        st.plotly_chart(fig_prob, use_container_width=True)
    with c2:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Class Distribution</div>', unsafe_allow_html=True)
        lc = int((df['Sales'] < threshold).sum())
        hc = int((df['Sales'] >= threshold).sum())
        fig_cd = go.Figure(go.Bar(
            x=[f'Low (< ${threshold})', f'High (≥ ${threshold})'],
            y=[lc, hc], marker_color=['#8b5cf6','#f59e0b'],
            text=[f'{lc:,}', f'{hc:,}'], textposition='outside'))
        fig_cd.update_layout(**PLT, height=280, showlegend=False,
                             xaxis=dict(**AX0, title=''), yaxis=dict(**AX, title='Orders'))
        st.plotly_chart(fig_cd, use_container_width=True)

    st.markdown(f"""<div class="successbox">
    <b>Interpretation:</b> With balanced class weights, the model achieves {acc*100:.1f}% accuracy.
    High-Value Precision = {p1:.2f}, Recall = {r1:.2f}, F1 = {f1:.2f}.
    The probability histogram shows how well the model separates the two classes.
    </div>""", unsafe_allow_html=True)

# ══════════════════════ TAB 4: Deep Analysis ═════════════════════════════════════
with t4:
    st.markdown("""<div class="infobox"><b>Deep Analysis</b> — Advanced prediction analytics including
    Year-over-Year growth, seasonal patterns, segment performance, and cross-dimensional insights.</div>""", unsafe_allow_html=True)

    # YoY Growth
    st.markdown('<div class="sec-head"><span class="sec-dot"></span>Year-over-Year Sales Growth</div>', unsafe_allow_html=True)
    yearly = df.groupby('Year')['Sales'].sum().reset_index()
    yearly['Growth'] = yearly['Sales'].pct_change() * 100
    yearly['Growth_str'] = yearly['Growth'].apply(lambda x: f"+{x:.1f}%" if x > 0 else f"{x:.1f}%" if pd.notna(x) else "—")
    c1, c2 = st.columns([2, 1])
    with c1:
        fig_yoy = go.Figure()
        fig_yoy.add_trace(go.Bar(x=yearly['Year'].astype(str), y=yearly['Sales'],
                                 marker_color=COLORS[:len(yearly)], text=[f"${v:,.0f}" for v in yearly['Sales']],
                                 textposition='outside'))
        fig_yoy.update_layout(**PLT, height=280, xaxis=dict(**AX0, title=''), yaxis=dict(**AX, title='Total Sales ($)'))
        st.plotly_chart(fig_yoy, use_container_width=True)
    with c2:
        st.markdown("")
        for _, row in yearly.iterrows():
            g = row['Growth_str']
            color = '#10b981' if (pd.notna(row['Growth']) and row['Growth'] > 0) else '#f43f5e' if pd.notna(row['Growth']) else '#6b7280'
            st.markdown(f"<div style='padding:8px 0'><b style='color:#1e1b4b'>{int(row['Year'])}</b> "
                        f"<span style='color:{color};font-weight:600'>{g}</span> "
                        f"<span style='color:#9ca3af'>· ${row['Sales']:,.0f}</span></div>", unsafe_allow_html=True)

    # Sales Heatmap
    st.markdown('<div class="sec-head"><span class="sec-dot"></span>Sales Heatmap (Month × Year)</div>', unsafe_allow_html=True)
    heatmap_data = df.pivot_table(values='Sales', index='Month', columns='Year', aggfunc='sum')
    month_labels = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    fig_hm = go.Figure(go.Heatmap(
        z=heatmap_data.values,
        x=[str(y) for y in heatmap_data.columns],
        y=[month_labels[m-1] for m in heatmap_data.index],
        colorscale=[[0,'#faf5ff'],[0.3,'#c4b5fd'],[0.6,'#8b5cf6'],[1,'#4c1d95']],
        text=np.round(heatmap_data.values, 0).astype(int),
        texttemplate='$%{text:,}', showscale=True,
        textfont=dict(size=10),
        colorbar=dict(title='Sales', tickformat='$,.0f')))
    fig_hm.update_layout(**PLT, height=380, yaxis=dict(autorange='reversed'))
    st.plotly_chart(fig_hm, use_container_width=True)

    # Segment × Category Analysis
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Segment × Category Sales</div>', unsafe_allow_html=True)
        sc_data = df.groupby(['Segment','Category'])['Sales'].sum().reset_index()
        fig_sc = px.bar(sc_data, x='Category', y='Sales', color='Segment', barmode='group',
                        color_discrete_sequence=COLORS[:3])
        fig_sc.update_layout(**PLT, height=300, xaxis=dict(**AX0, title=''), yaxis=dict(**AX, title='Sales ($)'),
                             legend=dict(font=dict(size=11)))
        st.plotly_chart(fig_sc, use_container_width=True)
    with c2:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Ship Mode Performance</div>', unsafe_allow_html=True)
        sm_data = df.groupby('Ship Mode').agg(
            Total_Sales=('Sales', 'sum'),
            Avg_Sales=('Sales', 'mean'),
            Orders=('Sales', 'count')
        ).reset_index().sort_values('Total_Sales', ascending=True)
        fig_sm = px.bar(sm_data, x='Total_Sales', y='Ship Mode', orientation='h',
                        color='Avg_Sales', color_continuous_scale=['#fef3c7','#f59e0b','#b45309'])
        fig_sm.update_layout(**PLT, height=300, coloraxis_showscale=False,
                             xaxis=dict(**AX, title='Total Sales ($)'), yaxis=dict(**AX0, title=''))
        st.plotly_chart(fig_sm, use_container_width=True)

    # State top/bottom
    st.markdown('<div class="sec-head"><span class="sec-dot"></span>Top & Bottom States by Average Order Value</div>', unsafe_allow_html=True)
    state_avg = df.groupby('State')['Sales'].mean().reset_index().rename(columns={'Sales': 'Avg_Sales'})
    c1, c2 = st.columns(2)
    with c1:
        top10 = state_avg.nlargest(10, 'Avg_Sales').sort_values('Avg_Sales', ascending=True)
        fig_top = px.bar(top10, x='Avg_Sales', y='State', orientation='h', color_discrete_sequence=['#10b981'])
        fig_top.update_layout(**PLT, height=300, xaxis=dict(**AX, title='Avg Sales ($)'), yaxis=dict(**AX0, title=''),
                              title=dict(text='Top 10 States', font=dict(size=13, color='#10b981')))
        st.plotly_chart(fig_top, use_container_width=True)
    with c2:
        bot10 = state_avg.nsmallest(10, 'Avg_Sales').sort_values('Avg_Sales', ascending=False)
        fig_bot = px.bar(bot10, x='Avg_Sales', y='State', orientation='h', color_discrete_sequence=['#f43f5e'])
        fig_bot.update_layout(**PLT, height=300, xaxis=dict(**AX, title='Avg Sales ($)'), yaxis=dict(**AX0, title=''),
                              title=dict(text='Bottom 10 States', font=dict(size=13, color='#f43f5e')))
        st.plotly_chart(fig_bot, use_container_width=True)

# ══════════════════════ TAB 5: Forecast ═══════════════════════════════════════════
with t5:
    st.markdown("""<div class="infobox"><b>Sales Forecast</b> — Linear trend fitted on monthly aggregated sales.
    Model: Total_Sales = a × Month_Number + b</div>""", unsafe_allow_html=True)

    mdf = df.groupby(['Year','Month'])['Sales'].sum().reset_index().sort_values(['Year','Month'])
    mdf['Period'] = pd.to_datetime(mdf[['Year','Month']].assign(day=1))
    mdf['Period_num'] = np.arange(len(mdf))

    trend = LinearRegression()
    trend.fit(mdf[['Period_num']], mdf['Sales'])
    trend_r2 = r2_score(mdf['Sales'], trend.predict(mdf[['Period_num']]))

    last_n = mdf['Period_num'].max()
    last_dt = mdf['Period'].max()
    fut_n  = np.arange(last_n+1, last_n+forecast_n+1)
    fut_dt = pd.date_range(start=last_dt + pd.DateOffset(months=1), periods=forecast_n, freq='MS')
    fut_s  = np.maximum(trend.predict(fut_n.reshape(-1,1)), 0)

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=mdf['Period'], y=mdf['Sales'], mode='lines',
                     name='Historical', line=dict(color='#8b5cf6', width=2.5),
                     fill='tozeroy', fillcolor='rgba(139,92,246,0.06)'))
    fig_fc.add_trace(go.Scatter(x=fut_dt, y=fut_s, mode='lines+markers',
                     name='Forecast', line=dict(color='#f59e0b', width=2.5, dash='dash'),
                     marker=dict(size=9, color='#f59e0b', line=dict(width=2, color='#fff'))))
    fig_fc.add_vline(x=last_dt.timestamp()*1000, line_dash='dot', line_color='#d1d5db',
                     annotation_text='Forecast Start', annotation_font_color='#9ca3af')
    fig_fc.update_layout(**PLT, height=340,
                         xaxis=dict(**AX0, title=''), yaxis=dict(**AX, title='Monthly Sales ($)'),
                         legend=dict(font=dict(size=12)))
    st.plotly_chart(fig_fc, use_container_width=True)

    c1, c2 = st.columns([1,1])
    with c1:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Forecast Table</div>', unsafe_allow_html=True)
        fc_df = pd.DataFrame({'Month': [d.strftime('%B %Y') for d in fut_dt],
                              'Forecasted Sales': [f"${v:,.0f}" for v in fut_s]})
        st.dataframe(fc_df, use_container_width=True, hide_index=True)
    with c2:
        st.markdown('<div class="sec-head"><span class="sec-dot"></span>Trend Fit</div>', unsafe_allow_html=True)
        tv = trend.predict(mdf[['Period_num']])
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=mdf['Period'], y=mdf['Sales'], mode='markers',
                         marker=dict(color='#8b5cf6', size=7, opacity=0.6), name='Actual'))
        fig_t.add_trace(go.Scatter(x=mdf['Period'], y=tv, mode='lines',
                         line=dict(color='#f43f5e', width=2), name='Trend Line'))
        fig_t.update_layout(**PLT, height=280, xaxis=dict(**AX0, title=''), yaxis=dict(**AX, title=''),
                            legend=dict(font=dict(size=11)))
        st.plotly_chart(fig_t, use_container_width=True)

    st.markdown(f"""<div class="warnbox">
    <b>Trend R² = {trend_r2:.3f}</b> — The linear trend captures {trend_r2*100:.1f}% of monthly sales variation.
    Slope = ${trend.coef_[0]:,.0f}/month. Forecasted values assume the same linear growth continues.
    </div>""", unsafe_allow_html=True)
