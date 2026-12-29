"""
SVM Analytics - a professional Streamlit app for a Support Vector Machine project.

Run:
    pip install streamlit scikit-learn pandas numpy plotly
    streamlit run app_pro.py

Put your CSV in the same folder as this file, or upload it from the sidebar.
"""
import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

st.set_page_config(page_title="SVM Analytics", page_icon="◆", layout="wide")

# Force the light theme, whatever the computer's setting is
for key, value in {"base": "light", "primaryColor": "#0f766e", "backgroundColor": "#faf8f4",
                   "secondaryBackgroundColor": "#f1ede5", "textColor": "#1f2933"}.items():
    st._config.set_option(f"theme.{key}", value)
if "themed" not in st.session_state:  # redraw once so the theme shows on first load
    st.session_state.themed = True
    st.rerun()

COLORS = ["#0f766e", "#c2714f", "#4c6a92", "#b08d2f", "#7c5c7e", "#6b8f5e", "#a8505a", "#5b6470"]

# ---------------------------------------------------------------- styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Inter:wght@400;500;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp input, .stApp button {font-family:'Inter',sans-serif;}
.stApp h1, .stApp h2, .stApp h3, .card .v, .result .big {font-family:'Fraunces',Georgia,serif;}
header[data-testid="stHeader"] {background:transparent;}
section[data-testid="stSidebar"] {border-right:1px solid #e3ddd1;}
.block-container {max-width:1150px; padding-top:2.5rem;}
.hero {border-bottom:1px solid #e3ddd1; padding-bottom:1rem; margin-bottom:1.5rem; animation:fade .8s ease both;}
.hero small {color:#0f766e; font-weight:600; letter-spacing:.16em;}
.hero h1 {font-size:2.5rem; margin:.2rem 0; padding:0; color:#15302e;}
.hero p {color:#6b7280; margin:0;}
.card {background:#fff; border:1px solid #e8e3d9; border-top:3px solid #0f766e; border-radius:10px;
       padding:1rem 1.2rem; box-shadow:0 2px 10px rgba(31,41,51,.05); animation:fade .6s ease both;
       transition:box-shadow .2s;}
.card:hover {box-shadow:0 8px 22px rgba(31,41,51,.10);}
.card .t {font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; color:#6b7280;}
.card .v {font-size:1.9rem; color:#15302e;}
.result {background:#fff; border:1px solid #e8e3d9; border-left:5px solid #0f766e; border-radius:10px;
         padding:1.2rem 1.5rem; margin:1rem 0; animation:fade .5s ease both;}
.result small {color:#6b7280; text-transform:uppercase; letter-spacing:.08em;}
.result .big {font-size:2rem; color:#0f766e;}
@keyframes fade {from{opacity:0; transform:translateY(8px)} to{opacity:1; transform:none}}
</style>
<div class="hero">
  <small>SUPPORT VECTOR MACHINE</small>
  <h1>SVM Analytics</h1>
  <p>Train a model, inspect its decision boundary and see what drives each prediction.</p>
</div>
""", unsafe_allow_html=True)


def card(col, label, value):
    col.markdown(f'<div class="card"><div class="t">{label}</div><div class="v">{value}</div></div>',
                 unsafe_allow_html=True)


def style(fig, height=450):
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      font=dict(family="Inter, sans-serif", color="#1f2933"), margin=dict(l=20, r=20, t=60, b=20))
    return fig


# ---------------------------------------------------------------- data
@st.cache_data
def demo_data():
    d = load_breast_cancer(as_frame=True)
    df = d.frame.copy()
    df["target"] = df["target"].map({0: "malignant", 1: "benign"})
    return df[list(d.feature_names[:6]) + ["target"]]


with st.sidebar:
    st.header("Model settings")
    upload = st.file_uploader("Upload your CSV", type="csv")
    local = sorted(Path(__file__).parent.glob("*.csv"))
    source = None
    if upload is None:
        source = st.selectbox("Or pick a dataset", [p.name for p in local] + ["Demo: breast cancer"])

try:
    if upload is not None:
        df = pd.read_csv(upload)
    elif source.startswith("Demo"):
        df = demo_data()
    else:
        df = pd.read_csv(Path(__file__).parent / source)
except Exception as e:
    st.error(f"Could not read that file: {e}")
    st.stop()

if df.shape[1] < 2 or len(df) < 10:
    st.error("The dataset needs at least 2 columns and 10 rows.")
    st.stop()

with st.sidebar:
    target = st.selectbox("Target column (what to predict)", df.columns, index=len(df.columns) - 1)
    ids = [c for c in df.columns
           if c != target and (str(c).lower() in ("id", "unnamed: 0") or str(c).lower().endswith("_id"))]
    drop = st.multiselect("Columns to ignore (IDs, names)", [c for c in df.columns if c != target], default=ids)
    y_all = df[target]
    guess_reg = pd.api.types.is_numeric_dtype(y_all) and y_all.nunique() > 15
    task = st.radio("Task", ["Classification", "Regression"], index=int(guess_reg))
    kernel = st.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"])
    C = st.select_slider("C (penalty for mistakes)", [0.01, 0.1, 0.5, 1, 5, 10, 50, 100], value=1)
    gamma = st.selectbox("Gamma", ["scale", "auto"])

data = df.drop(columns=drop).dropna(subset=[target])
X = data.drop(columns=[target]).dropna(axis=1, how="all")
y = data[target]
is_clf = task == "Classification"

if X.shape[1] == 0:
    st.error("No feature columns left. Ignore fewer columns.")
    st.stop()
if not is_clf and not pd.api.types.is_numeric_dtype(y):
    st.error("Regression needs a numeric target. Switch to Classification.")
    st.stop()
if is_clf:
    y = y.astype(str)
    counts = y.value_counts()
    if len(counts) < 2 or len(counts) > 20 or counts.min() < 5:
        st.error("Classification needs 2-20 classes with at least 5 rows each. Check the target column.")
        st.stop()
if len(X) > 5000:
    st.info("Large dataset: using a random 5,000 rows so SVM stays fast.")
    X = X.sample(5000, random_state=42)
    y = y.loc[X.index]

num = X.select_dtypes(include="number").columns.tolist()
cat = [c for c in X.columns if c not in num]
X = X.astype({c: "object" for c in cat})


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Training the SVM...")
def train(X, y, num, cat, is_clf, kernel, C, gamma):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=30))]), cat),
    ])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42,
                                          stratify=y if is_clf and len(y) * 0.2 >= y.nunique() else None)
    if is_clf:
        est = CalibratedClassifierCV(SVC(kernel=kernel, C=C, gamma=gamma),
                                     cv=min(3, int(ytr.value_counts().min())), ensemble=False)
    else:
        est = TransformedTargetRegressor(SVR(kernel=kernel, C=C, gamma=gamma), transformer=StandardScaler())
    model = Pipeline([("prep", prep), ("svm", est)]).fit(Xtr, ytr)
    return model, Xte, yte


model, Xte, yte = train(X, y, num, cat, is_clf, kernel, C, gamma)
pred = model.predict(Xte)

c1, c2, c3, c4 = st.columns(4)
card(c1, "Rows", f"{len(X):,}")
card(c2, "Features", X.shape[1])
if is_clf:
    card(c3, "Test accuracy", f"{accuracy_score(yte, pred):.1%}")
    card(c4, "F1 score", f"{f1_score(yte, pred, average='weighted'):.2f}")
else:
    card(c3, "R² score", f"{r2_score(yte, pred):.2f}")
    card(c4, "Mean abs. error", f"{mean_absolute_error(yte, pred):,.2f}")
st.write("")

tab1, tab2, tab3 = st.tabs(["Prediction", "Decision boundary", "Performance"])


# ---------------------------------------------------------------- unique feature: flip finder
def flip_finder(row, current):
    """For each feature, find the smallest single change that flips the prediction."""
    found = []
    for col in X.columns:
        if col in num:
            values = np.unique(np.linspace(X[col].min(), X[col].max(), 120))
        else:
            values = X[col].dropna().unique()[:30]
        if len(values) == 0:
            continue
        trial = pd.concat([row] * len(values), ignore_index=True)
        trial[col] = values
        out = model.predict(trial)
        flips = np.where(out != current)[0]
        if len(flips) == 0:
            continue
        if col in num:
            spread = X[col].std() or 1
            dist = np.abs(values[flips] - row[col].iloc[0]) / spread
            i = flips[dist.argmin()]
            found.append((dist.min(), col, row[col].iloc[0], values[i], out[i]))
        else:
            found.append((1.0, col, row[col].iloc[0], values[flips[0]], out[flips[0]]))
    return sorted(found, key=lambda t: t[0])[:3]


with tab1:
    st.subheader("Enter the values")
    with st.form("predict"):
        cols = st.columns(3)
        entry = {}
        for i, col in enumerate(X.columns):
            box = cols[i % 3]
            if col in num:
                med = X[col].median()
                entry[col] = box.number_input(col, value=float(0 if pd.isna(med) else med), format="%.4f")
            else:
                entry[col] = box.selectbox(col, X[col].dropna().unique())
        go_btn = st.form_submit_button("Run prediction", type="primary")

    if go_btn:
        row = pd.DataFrame([entry])
        result = model.predict(row)[0]
        shown = result if is_clf else f"{result:,.2f}"
        st.markdown(f'<div class="result"><small>Predicted {html.escape(str(target))}</small>'
                    f'<div class="big">{html.escape(str(shown))}</div></div>', unsafe_allow_html=True)

        if is_clf:
            proba = model.predict_proba(row)[0]
            fig = go.Figure(go.Bar(x=proba, y=model.classes_, orientation="h",
                                   marker_color=COLORS[:len(proba)] if len(proba) <= 8 else None,
                                   text=[f"{p:.1%}" for p in proba]))
            fig.update_layout(title="Confidence", xaxis_range=[0, 1])
            st.plotly_chart(style(fig, 280))

            st.subheader("What would change the outcome?")
            tips = flip_finder(row, result)
            if not tips:
                st.success("Very stable: changing any single feature does not flip this prediction.")
            for _, col, old, new, label in tips:
                fmt = (lambda v: f"{v:.4g}") if col in num else str
                st.info(f"Change **{col}** from **{fmt(old)}** to **{fmt(new)}** and the model predicts **{label}**.")
            st.caption("This describes how the model behaves, not real-world cause and effect.")


# ---------------------------------------------------------------- boundary movie
@st.cache_data(show_spinner="Building the decision boundary...")
def movie(X_num, labels, kernel, gamma):
    Z = PCA(n_components=2, random_state=42).fit_transform(X_num)
    classes, codes = np.unique(labels, return_inverse=True)
    pad = 0.5
    gx = np.linspace(Z[:, 0].min() - pad, Z[:, 0].max() + pad, 90)
    gy = np.linspace(Z[:, 1].min() - pad, Z[:, 1].max() + pad, 90)
    xx, yy = np.meshgrid(gx, gy)
    shots = []
    for c in [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100]:
        m = SVC(kernel=kernel, C=c, gamma=gamma, max_iter=20000).fit(Z, codes)
        area = m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        shots.append((c, area, m.support_, m.score(Z, codes)))
    return Z, codes, classes, gx, gy, shots


with tab2:
    if not is_clf:
        st.info("The boundary view is available for classification.")
    elif len(num) < 2:
        st.info("The boundary movie needs at least 2 numeric features.")
    else:
        sample = X[num].sample(min(len(X), 600), random_state=1)
        clean = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(sample))
        Z, codes, classes, gx, gy, shots = movie(clean, y.loc[sample.index].to_numpy(), kernel, gamma)
        k = len(classes)
        scale = []
        for i in range(k):
            scale += [[i / k, COLORS[i % 8]], [(i + 1) / k, COLORS[i % 8]]]

        def traces(area, sv):
            out = [go.Contour(x=gx, y=gy, z=area, colorscale=scale, zmin=-0.5, zmax=k - 0.5,
                              opacity=0.18, showscale=False, line_width=2, hoverinfo="skip")]
            for i, name in enumerate(classes):
                p = Z[codes == i]
                out.append(go.Scatter(x=p[:, 0], y=p[:, 1], mode="markers", name=str(name),
                                      marker=dict(color=COLORS[i % 8], size=8)))
            out.append(go.Scatter(x=Z[sv, 0], y=Z[sv, 1], mode="markers", name="Support vectors",
                                  marker=dict(symbol="circle-open", size=14, color="#1f2933")))
            return out

        def title(c, acc, n):
            return f"C = {c}  |  support vectors: {n}  |  fit on this view: {acc:.0%}"

        frames = [go.Frame(name=str(c), data=traces(a, sv), layout=dict(title=title(c, acc, len(sv))))
                  for c, a, sv, acc in shots]
        fig = go.Figure(data=traces(shots[0][1], shots[0][2]), frames=frames)
        play = dict(frame=dict(duration=800, redraw=True), transition=dict(duration=300), fromcurrent=True)
        fig.update_layout(
            title=title(shots[0][0], shots[0][3], len(shots[0][2])),
            updatemenus=[dict(type="buttons", x=0, y=-0.12, xanchor="left", direction="left",
                              bgcolor="#f1ede5", buttons=[
                                  dict(label="▶ Play", method="animate", args=[None, play]),
                                  dict(label="⏸ Pause", method="animate",
                                       args=[[None], dict(mode="immediate", frame=dict(duration=0))])])],
            sliders=[dict(y=-0.2, currentvalue=dict(prefix="C = "), steps=[
                dict(label=str(c), method="animate",
                     args=[[str(c)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                for c, *_ in shots])])
        st.plotly_chart(style(fig, 680))
        st.caption("Press Play to watch the boundary change as C grows. This is a 2D (PCA) view of the "
                   "numeric features, so its score differs from the test accuracy above.")

with tab3:
    if is_clf:
        labels = sorted(y.unique())
        cm = confusion_matrix(yte, pred, labels=labels)
        fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale="Teal", text=cm, texttemplate="%{text}"))
        fig.update_layout(title="Confusion matrix", xaxis_title="Predicted", yaxis_title="Actual",
                          yaxis_autorange="reversed")
    else:
        fig = go.Figure(go.Scatter(x=yte, y=pred, mode="markers", name="Test rows",
                                   marker=dict(color="#0f766e")))
        lim = [float(min(yte.min(), pred.min())), float(max(yte.max(), pred.max()))]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfect", line=dict(color="#c2714f", dash="dash")))
        fig.update_layout(title="Actual vs predicted", xaxis_title="Actual", yaxis_title="Predicted")
    st.plotly_chart(style(fig))
    with st.expander("Peek at the data"):
        st.dataframe(df.head(50))