"""
AutoInsights — Interactive Streamlit CSV Analysis App
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoInsights",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:        #0a0a0f;
    --surface:   #12121a;
    --card:      #1a1a26;
    --border:    #2a2a3d;
    --accent1:   #6ee7b7;
    --accent2:   #818cf8;
    --accent3:   #fb923c;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --danger:    #f43f5e;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    font-family: 'DM Sans', sans-serif;
    color: var(--text);
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}

[data-testid="stHeader"] { background: transparent !important; }

h1, h2, h3 { font-family: 'Space Mono', monospace !important; }

.hero {
    text-align: center;
    padding: 3rem 1rem 2rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 3.2rem;
    font-weight: 700;
    letter-spacing: -2px;
    background: linear-gradient(135deg, var(--accent1), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.hero-sub {
    font-size: 1.05rem;
    color: var(--muted);
    margin-top: 0.5rem;
    font-weight: 300;
    letter-spacing: 0.5px;
}

.metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent1), var(--accent2));
}
.metric-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--accent1);
    line-height: 1.2;
    margin-top: 0.2rem;
}

.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 3px;
    color: var(--accent2);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

.insight-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent1);
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
    font-size: 0.92rem;
}
.insight-card.warn {
    border-left-color: var(--accent3);
}
.insight-card.danger {
    border-left-color: var(--danger);
}

.tag {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    padding: 2px 8px;
    border-radius: 4px;
    background: var(--border);
    color: var(--muted);
    margin-right: 4px;
    letter-spacing: 0.5px;
}
.tag.num { background: rgba(110,231,183,0.12); color: var(--accent1); }
.tag.cat { background: rgba(129,140,248,0.12); color: var(--accent2); }

/* Make all Streamlit metric containers dark */
[data-testid="metric-container"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 1rem !important;
}

/* Dataframe styling */
[data-testid="stDataFrame"] { border: 1px solid var(--border) !important; border-radius: 8px; }

/* Plot backgrounds */
.stPlotlyChart, .element-container { color: var(--text); }

/* File uploader */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
    background: var(--card) !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover { border-color: var(--accent2) !important; }

/* Selectbox */
[data-testid="stSelectbox"] > div { background: var(--card) !important; border-color: var(--border) !important; }

/* Divider */
hr { border-color: var(--border) !important; }

/* Tabs */
[data-testid="stTabs"] [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 1px;
    color: var(--muted) !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    color: var(--accent1) !important;
    border-bottom-color: var(--accent1) !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

/* Spinner */
[data-testid="stSpinner"] { color: var(--accent1) !important; }
</style>
""", unsafe_allow_html=True)

# ── Plotting theme ────────────────────────────────────────────────────────────
DARK_BG  = "#0a0a0f"
CARD_BG  = "#1a1a26"
BORDER   = "#2a2a3d"
ACCENT1  = "#6ee7b7"
ACCENT2  = "#818cf8"
ACCENT3  = "#fb923c"
DANGER   = "#f43f5e"
TEXT     = "#e2e8f0"
MUTED    = "#64748b"

def apply_dark_style(fig, ax_or_axes=None):
    fig.patch.set_facecolor(CARD_BG)
    axes = ax_or_axes if ax_or_axes is not None else fig.get_axes()
    if not isinstance(axes, list): axes = [axes]
    for ax in axes:
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        if ax.get_title(): ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def get_column_types(df):
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return numeric_cols, cat_cols


def compute_summary(df):
    numeric_cols, cat_cols = get_column_types(df)
    stats = {}

    if numeric_cols:
        desc = df[numeric_cols].describe().T
        desc["missing"] = df[numeric_cols].isnull().sum()
        desc["missing_%"] = (desc["missing"] / len(df) * 100).round(1)
        desc["skew"] = df[numeric_cols].skew().round(3)
        desc["kurtosis"] = df[numeric_cols].kurtosis().round(3)
        stats["numeric"] = desc

    if cat_cols:
        cat_stats = []
        for col in cat_cols:
            cat_stats.append({
                "column": col,
                "unique": df[col].nunique(),
                "missing": df[col].isnull().sum(),
                "missing_%": round(df[col].isnull().sum() / len(df) * 100, 1),
                "top_value": df[col].mode().iloc[0] if not df[col].mode().empty else "—",
                "top_freq_%": round(df[col].value_counts(normalize=True).iloc[0] * 100, 1)
                              if not df[col].value_counts().empty else 0,
            })
        stats["categorical"] = pd.DataFrame(cat_stats).set_index("column")

    return stats


def generate_insights(df, stats):
    insights = []
    numeric_cols, cat_cols = get_column_types(df)

    # Missing data
    missing = df.isnull().sum()
    high_missing = missing[missing / len(df) > 0.2]
    for col in high_missing.index:
        pct = round(high_missing[col] / len(df) * 100, 1)
        insights.append(("warn", f"**{col}** has {pct}% missing values — consider imputation or dropping."))

    # High skew
    if numeric_cols:
        skews = df[numeric_cols].skew()
        for col, sk in skews.items():
            if abs(sk) > 2:
                insights.append(("warn", f"**{col}** is highly skewed (skew={sk:.2f}) — log transform may help."))

    # High cardinality
    for col in cat_cols:
        u = df[col].nunique()
        if u > 50:
            insights.append(("warn", f"**{col}** has {u} unique values — high cardinality, consider encoding strategy."))
        elif u == len(df):
            insights.append(("danger", f"**{col}** appears to be a unique identifier — not useful for modelling."))

    # Constant columns
    for col in df.columns:
        if df[col].nunique() <= 1:
            insights.append(("danger", f"**{col}** has only one unique value — no predictive power, drop it."))

    # Duplicate rows
    dupes = df.duplicated().sum()
    if dupes > 0:
        insights.append(("warn", f"Found **{dupes}** duplicate rows ({round(dupes/len(df)*100,1)}%) — consider deduplication."))

    # Strong correlations
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        strong = [(c, r, round(upper.loc[r, c], 2))
                  for c in upper.columns for r in upper.index
                  if pd.notna(upper.loc[r, c]) and upper.loc[r, c] > 0.85]
        for c1, c2, v in strong[:3]:
            insights.append(("info", f"**{c1}** and **{c2}** are highly correlated ({v}) — potential multicollinearity."))

    if not insights:
        insights.append(("info", "✓ Dataset looks clean — no major data quality issues detected."))

    return insights


def plot_distributions(df, numeric_cols):
    n = min(len(numeric_cols), 9)
    cols_to_plot = numeric_cols[:n]
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes = np.array(axes).flatten()

    palette = [ACCENT1, ACCENT2, ACCENT3, "#f472b6", "#34d399", "#60a5fa",
               "#a78bfa", "#fbbf24", "#fb923c"]

    for i, col in enumerate(cols_to_plot):
        ax = axes[i]
        data = df[col].dropna()
        ax.hist(data, bins=30, color=palette[i % len(palette)],
                alpha=0.85, edgecolor=CARD_BG, linewidth=0.5)
        ax.set_title(col, color=TEXT, fontsize=10, pad=6, fontweight="bold")
        ax.set_xlabel("")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", color=TEXT, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    apply_dark_style(fig, list(axes[:n]))
    return fig


def plot_correlation_heatmap(df, numeric_cols):
    corr = df[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(max(7, len(numeric_cols) * 0.8),
                                    max(6, len(numeric_cols) * 0.7)))
    cmap = sns.diverging_palette(150, 275, s=80, l=55, n=256, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
                annot=len(numeric_cols) <= 15,
                fmt=".2f", annot_kws={"size": 8, "color": TEXT},
                linewidths=0.4, linecolor=DARK_BG,
                square=True, ax=ax,
                cbar_kws={"shrink": 0.8, "label": "Pearson r"})
    ax.set_title("Correlation Heatmap", color=TEXT, fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(colors=MUTED, labelsize=9, rotation=45)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(MUTED)
    ax.figure.axes[-1].yaxis.label.set_color(MUTED)
    ax.figure.axes[-1].tick_params(colors=MUTED)
    apply_dark_style(fig, ax)
    fig.tight_layout()
    return fig


def detect_outliers(df, numeric_cols):
    results = {}

    # IQR method
    iqr_counts = {}
    for col in numeric_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        iqr_counts[col] = int(mask.sum())
    results["iqr"] = iqr_counts

    # Isolation Forest (global)
    if len(numeric_cols) >= 2 and len(df) >= 20:
        X = df[numeric_cols].fillna(df[numeric_cols].median())
        iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
        scores = iso.fit_predict(X)
        results["iso_count"] = int((scores == -1).sum())
        results["iso_pct"]   = round(results["iso_count"] / len(df) * 100, 1)
        df = df.copy()
        df["_outlier"] = scores == -1
        results["df_with_flag"] = df
    else:
        results["iso_count"] = None

    return results


def plot_outlier_boxplots(df, numeric_cols):
    n = min(len(numeric_cols), 8)
    cols = numeric_cols[:n]

    fig, ax = plt.subplots(figsize=(max(8, n * 1.1), 5))
    data_to_plot = [df[c].dropna().values for c in cols]
    bp = ax.boxplot(data_to_plot, patch_artist=True, notch=False,
                    medianprops={"color": ACCENT3, "linewidth": 2},
                    whiskerprops={"color": MUTED},
                    capprops={"color": MUTED},
                    flierprops={"marker": "o", "color": DANGER,
                                "markersize": 4, "alpha": 0.5,
                                "markerfacecolor": DANGER})

    colors = [ACCENT1, ACCENT2, ACCENT3, "#f472b6", "#34d399",
              "#60a5fa", "#a78bfa", "#fbbf24"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color + "33")
        patch.set_edgecolor(color)
        patch.set_linewidth(1.5)

    ax.set_xticks(range(1, n + 1))
    ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=9)
    ax.set_title("Outlier Detection — Box Plots", color=TEXT, fontsize=13, fontweight="bold")
    apply_dark_style(fig, ax)
    fig.tight_layout()
    return fig


def plot_outlier_scatter(df, numeric_cols):
    if len(numeric_cols) < 2:
        return None
    x_col, y_col = numeric_cols[0], numeric_cols[1]
    flag = df.get("_outlier", pd.Series([False] * len(df)))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df.loc[~flag, x_col], df.loc[~flag, y_col],
               c=ACCENT2, alpha=0.5, s=20, label="Normal", zorder=2)
    ax.scatter(df.loc[flag, x_col], df.loc[flag, y_col],
               c=DANGER, alpha=0.85, s=45, label="Outlier", marker="X", zorder=3)
    ax.set_xlabel(x_col); ax.set_ylabel(y_col)
    ax.set_title(f"Isolation Forest Outliers  [{x_col} vs {y_col}]",
                 color=TEXT, fontsize=11, fontweight="bold")
    ax.legend(facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
    apply_dark_style(fig, ax)
    fig.tight_layout()
    return fig


def compute_feature_importance(df, target_col):
    numeric_cols, cat_cols = get_column_types(df)
    df_model = df.copy()

    # Encode categoricals
    le = LabelEncoder()
    for col in cat_cols:
        if col != target_col:
            df_model[col] = df_model[col].astype(str).fillna("__missing__")
            df_model[col] = le.fit_transform(df_model[col])

    feature_cols = [c for c in df_model.columns if c != target_col]
    df_model = df_model[feature_cols + [target_col]].dropna()

    if len(df_model) < 10:
        return None, "Not enough rows after dropping NaNs."

    X = df_model[feature_cols]
    y = df_model[target_col]

    # Decide regressor vs classifier
    if target_col in numeric_cols and y.nunique() > 10:
        model = RandomForestRegressor(n_estimators=150, random_state=42,
                                      max_depth=8, n_jobs=-1)
        task = "regression"
    else:
        y_enc = le.fit_transform(y.astype(str)) if y.dtype == object else y
        model = RandomForestClassifier(n_estimators=150, random_state=42,
                                       max_depth=8, n_jobs=-1, class_weight="balanced")
        y = y_enc
        task = "classification"

    model.fit(X, y)
    importances = pd.Series(model.feature_importances_, index=feature_cols) \
                    .sort_values(ascending=False)
    return importances, task


def plot_feature_importance(importances, target_col, task):
    top = importances.head(15)
    n   = len(top)

    fig, ax = plt.subplots(figsize=(9, max(4, n * 0.42)))
    colors = [ACCENT1 if v >= top.iloc[0] * 0.5 else ACCENT2
              for v in top.values]
    bars = ax.barh(top.index[::-1], top.values[::-1],
                   color=colors[::-1], edgecolor=CARD_BG, linewidth=0.4)

    # Value labels
    for bar, val in zip(bars, top.values[::-1]):
        ax.text(bar.get_width() + top.max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8.5, color=MUTED)

    ax.set_xlabel("Importance Score", color=MUTED)
    ax.set_title(f"Feature Importance → target: [{target_col}]  ({task})",
                 color=TEXT, fontsize=11, fontweight="bold")
    ax.set_xlim(0, top.max() * 1.18)
    apply_dark_style(fig, ax)
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1.2rem 0 0.8rem;'>
        <span style='font-family:Space Mono,monospace; font-size:1.3rem;
                     font-weight:700; color:#6ee7b7;'>⬡ AutoInsights</span>
        <p style='font-size:0.72rem; color:#64748b; margin:4px 0 0;
                  letter-spacing:1px; text-transform:uppercase;'>v1.0 · CSV Analyzer</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Upload Dataset**")
    uploaded = st.file_uploader("Drop a CSV file", type=["csv"], label_visibility="collapsed")

    if uploaded:
        st.markdown("---")
        st.markdown("**Settings**")
        sample_n = st.slider("Row sample limit", 500, 50_000, 10_000, step=500,
                             help="Cap rows for performance on huge files")
        show_raw = st.checkbox("Show raw data preview", value=True)
        run_fi   = st.checkbox("Run feature importance", value=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem; color:#64748b; line-height:1.8;'>
        <b style='color:#818cf8;'>What this does</b><br>
        ① Summary stats &amp; quality checks<br>
        ② Correlation heatmap<br>
        ③ Outlier detection (IQR + Isolation Forest)<br>
        ④ Feature importance (Random Forest)<br><br>
        <b style='color:#818cf8;'>Stack</b><br>
        Python · pandas · scikit-learn<br>
        matplotlib · seaborn · Streamlit
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero">
    <p class="hero-title">AutoInsights</p>
    <p class="hero-sub">Upload any CSV · Get instant statistical intelligence</p>
</div>
""", unsafe_allow_html=True)

if not uploaded:
    # Landing state
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("⬡", "Summary Stats", "Descriptive stats, missing values, skewness, kurtosis"),
        ("◈", "Correlations", "Heatmap of Pearson correlations across all numeric features"),
        ("◉", "Outlier Detection", "IQR boxplots + Isolation Forest anomaly flagging"),
        ("◆", "Feature Importance", "Random Forest importances for any chosen target"),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c4], cards):
        col.markdown(f"""
        <div class="metric-card" style="text-align:center; min-height:140px;">
            <div style="font-size:1.8rem; color:#818cf8; margin-bottom:0.5rem;">{icon}</div>
            <div style="font-family:'Space Mono',monospace; font-size:0.85rem;
                        font-weight:700; color:#e2e8f0;">{title}</div>
            <div style="font-size:0.78rem; color:#64748b; margin-top:0.4rem;
                        line-height:1.5;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style='text-align:center; margin-top:3rem; color:#64748b; font-size:0.88rem;'>
        ← Upload a CSV from the sidebar to begin analysis
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_csv(file, n):
    df = pd.read_csv(file, nrows=n)
    return df

with st.spinner("Reading file…"):
    df = load_csv(uploaded, sample_n)

numeric_cols, cat_cols = get_column_types(df)

# ── Top metrics ───────────────────────────────────────────────────────────────
m1, m2, m3, m4, m5 = st.columns(5)
missing_pct = round(df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100, 1)
dupes       = df.duplicated().sum()

for col, label, val, fmt in [
    (m1, "ROWS",          f"{len(df):,}",                  ""),
    (m2, "COLUMNS",       f"{df.shape[1]}",                ""),
    (m3, "NUMERIC FEATS", f"{len(numeric_cols)}",          ""),
    (m4, "MISSING DATA",  f"{missing_pct}%",               ""),
    (m5, "DUPLICATE ROWS",f"{dupes}",                      ""),
]:
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{val}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Raw preview ───────────────────────────────────────────────────────────────
if show_raw:
    with st.expander("📋 Raw Data Preview", expanded=False):
        st.dataframe(df.head(100), use_container_width=True, height=260)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "  📊  Summary Stats  ",
    "  🔥  Correlations  ",
    "  🎯  Outliers  ",
    "  🌲  Feature Importance  ",
])

# ─────────────────────────────── TAB 1: SUMMARY ─────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Statistical Summary</div>', unsafe_allow_html=True)

    stats = compute_summary(df)
    insights = generate_insights(df, stats)

    # Insights
    st.markdown('<div class="section-header">Auto-Detected Insights</div>', unsafe_allow_html=True)
    for kind, msg in insights:
        st.markdown(f'<div class="insight-card {kind if kind != "info" else ""}">{msg}</div>',
                    unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if "numeric" in stats:
        st.markdown('<div class="section-header">Numeric Features</div>', unsafe_allow_html=True)
        st.dataframe(stats["numeric"].style.format("{:.2f}", na_rep="—")
                     .background_gradient(subset=["missing_%"], cmap="Reds")
                     .background_gradient(subset=["skew"], cmap="RdBu_r"),
                     use_container_width=True, height=300)

    if "categorical" in stats:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Categorical Features</div>', unsafe_allow_html=True)
        st.dataframe(stats["categorical"], use_container_width=True)

    if numeric_cols:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Distributions</div>', unsafe_allow_html=True)
        with st.spinner("Plotting distributions…"):
            fig = plot_distributions(df, numeric_cols)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


# ─────────────────────────────── TAB 2: CORRELATIONS ────────────────────────
with tab2:
    if len(numeric_cols) < 2:
        st.info("Need at least 2 numeric columns for correlation analysis.")
    else:
        st.markdown('<div class="section-header">Pearson Correlation Heatmap</div>',
                    unsafe_allow_html=True)
        with st.spinner("Computing correlations…"):
            fig = plot_correlation_heatmap(df, numeric_cols)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # Top correlations table
        corr = df[numeric_cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        pairs = (upper.stack().reset_index()
                 .rename(columns={"level_0": "Feature A", "level_1": "Feature B", 0: "|r|"})
                 .sort_values("|r|", ascending=False)
                 .head(20))
        pairs["|r|"] = pairs["|r|"].round(4)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Top Correlated Pairs</div>', unsafe_allow_html=True)
        st.dataframe(pairs, use_container_width=True, hide_index=True, height=350)


# ─────────────────────────────── TAB 3: OUTLIERS ────────────────────────────
with tab3:
    if not numeric_cols:
        st.info("No numeric columns found for outlier detection.")
    else:
        with st.spinner("Detecting outliers…"):
            out = detect_outliers(df, numeric_cols)

        # Summary cards
        iso_n = out.get("iso_count")
        cols_o = st.columns([1, 1, 2])
        iqr_total = sum(out["iqr"].values())
        cols_o[0].markdown(f"""
        <div class="metric-card">
            <div class="metric-label">IQR Outlier Cells</div>
            <div class="metric-value" style="color:#fb923c;">{iqr_total:,}</div>
        </div>""", unsafe_allow_html=True)
        if iso_n is not None:
            cols_o[1].markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Isolation Forest Anomalies</div>
                <div class="metric-value" style="color:#f43f5e;">{iso_n:,}
                  <span style="font-size:0.8rem; color:#64748b;">({out['iso_pct']}%)</span>
                </div>
            </div>""", unsafe_allow_html=True)

        # IQR per column
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">IQR Outliers per Feature</div>',
                    unsafe_allow_html=True)
        iqr_df = (pd.DataFrame.from_dict(out["iqr"], orient="index", columns=["Outlier Count"])
                  .assign(**{"% of rows": lambda x: (x["Outlier Count"] / len(df) * 100).round(1)})
                  .sort_values("Outlier Count", ascending=False))
        st.dataframe(iqr_df, use_container_width=True, height=220)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Box Plots</div>', unsafe_allow_html=True)
        fig_bp = plot_outlier_boxplots(df, numeric_cols)
        st.pyplot(fig_bp, use_container_width=True)
        plt.close(fig_bp)

        # Scatter with Isolation Forest flags
        df_flagged = out.get("df_with_flag", df)
        if "_outlier" in df_flagged.columns and len(numeric_cols) >= 2:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">Isolation Forest — Anomaly Scatter</div>',
                        unsafe_allow_html=True)

            ca, cb = st.columns(2)
            x_sel = ca.selectbox("X axis", numeric_cols, index=0, key="ox")
            y_sel = cb.selectbox("Y axis", numeric_cols, index=min(1, len(numeric_cols)-1), key="oy")

            flag = df_flagged["_outlier"]
            fig_sc, ax_sc = plt.subplots(figsize=(9, 5))
            ax_sc.scatter(df_flagged.loc[~flag, x_sel], df_flagged.loc[~flag, y_sel],
                          c=ACCENT2, alpha=0.45, s=18, label="Normal")
            ax_sc.scatter(df_flagged.loc[flag, x_sel], df_flagged.loc[flag, y_sel],
                          c=DANGER, alpha=0.9, s=50, marker="X", label="Anomaly")
            ax_sc.set_xlabel(x_sel); ax_sc.set_ylabel(y_sel)
            ax_sc.set_title(f"Anomalies: {x_sel} vs {y_sel}",
                            color=TEXT, fontsize=11, fontweight="bold")
            ax_sc.legend(facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
            apply_dark_style(fig_sc, ax_sc)
            fig_sc.tight_layout()
            st.pyplot(fig_sc, use_container_width=True)
            plt.close(fig_sc)

            # Download flagged CSV
            st.markdown("<br>", unsafe_allow_html=True)
            csv_out = df_flagged.to_csv(index=False).encode()
            st.download_button("⬇ Download flagged dataset (CSV)",
                               csv_out, "flagged_outliers.csv", "text/csv")


# ─────────────────────────────── TAB 4: FEATURE IMPORTANCE ───────────────────
with tab4:
    if not run_fi:
        st.info("Enable 'Run feature importance' in the sidebar.")
    elif len(numeric_cols) < 2 and len(cat_cols) == 0:
        st.info("Need multiple features for importance analysis.")
    else:
        st.markdown('<div class="section-header">Select Target Variable</div>',
                    unsafe_allow_html=True)
        all_cols = df.columns.tolist()
        target = st.selectbox("Target column", all_cols,
                              index=len(all_cols) - 1, key="fi_target")
        st.markdown(f"""
        <div class="insight-card" style="margin-bottom:1rem;">
            Fitting a <b>Random Forest</b> model to predict <b>{target}</b> and
            extracting <code>feature_importances_</code>. Numeric and categorical
            features are both supported — categoricals are label-encoded automatically.
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("Training Random Forest…"):
            importances, task = compute_feature_importance(df, target)

        if importances is None:
            st.error(f"Could not compute feature importance: {task}")
        else:
            st.markdown(f"""
            <div class="metric-card" style="display:inline-block; margin-bottom:1rem;">
                <div class="metric-label">Task Type</div>
                <div class="metric-value" style="font-size:1.2rem; color:#818cf8;">{task.upper()}</div>
            </div>
            """, unsafe_allow_html=True)

            fig_fi = plot_feature_importance(importances, target, task)
            st.pyplot(fig_fi, use_container_width=True)
            plt.close(fig_fi)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">Importance Scores Table</div>',
                        unsafe_allow_html=True)
            imp_df = importances.reset_index()
            imp_df.columns = ["Feature", "Importance"]
            imp_df["Cumulative"] = imp_df["Importance"].cumsum().round(4)
            imp_df["Importance"] = imp_df["Importance"].round(5)
            st.dataframe(imp_df, use_container_width=True, hide_index=True, height=320)

            # Insight: top 3 features
            top3 = importances.head(3).index.tolist()
            st.markdown(f"""
            <div class="insight-card" style="margin-top:1rem;">
                <b>Top predictors of [{target}]:</b> {', '.join(f'<code>{f}</code>' for f in top3)}<br>
                <span style='color:#64748b; font-size:0.85rem;'>
                Combined importance: {importances.head(3).sum():.1%} of total signal
                </span>
            </div>
            """, unsafe_allow_html=True)

            csv_fi = importances.reset_index().to_csv(index=False).encode()
            st.download_button("⬇ Download importance scores",
                               csv_fi, "feature_importance.csv", "text/csv")
