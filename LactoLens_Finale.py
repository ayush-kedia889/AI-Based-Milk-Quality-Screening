"""LactoLens - AI-assisted milk quality screening from multisensor data (Streamlit dashboard).
Single-file version: only this file is needed. A data/ folder is created automatically next to it."""
from datetime import date, datetime

import pandas as pd
from pathlib import Path
import streamlit as st
import altair as alt



# ======== Data handling (CSV storage) ========

DATA_FILE = Path(__file__).resolve().parent / "data" / "milk_samples.csv"
COLUMNS = ["sample_id", "timestamp", "ph", "temperature_c", "turbidity_raw", "conductivity_ms_cm"]
NUMERIC = ["ph", "temperature_c", "turbidity_raw", "conductivity_ms_cm"]

# Limits used for validation (change these to match your hardware)
PH_RANGE = (0.0, 14.0)
TEMP_RANGE = (0.0, 100.0)
TURBIDITY_RANGE = (0.0, 4095.0)  # ESP32 12-bit ADC raw value
CONDUCTIVITY_RANGE = (0.0, 20.0)  # mS/cm (fresh milk is typically about 4 - 6 mS/cm)


def _empty():
    return pd.DataFrame(columns=COLUMNS)


def load_samples():
    """Read saved samples. Returns an empty table if the file is missing or broken."""
    try:
        if not DATA_FILE.exists() or DATA_FILE.stat().st_size == 0:
            return _empty()
        df = pd.read_csv(DATA_FILE, dtype={"sample_id": str})
    except Exception:
        return _empty()
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[COLUMNS].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["sample_id", "timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def save_samples(df):
    """Write the full table back to CSV."""
    out = df[COLUMNS].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA_FILE, index=False)


def validate_sample(sample_id, ph, temp, turb, cond, existing_ids):
    """Return a list of error messages (empty list = valid)."""
    errors = []
    sid = (sample_id or "").strip()
    if not sid:
        errors.append("Sample ID cannot be empty.")
    elif sid in set(existing_ids):
        errors.append(f"Sample ID '{sid}' already exists. Use a unique ID.")
    for name, value, (lo, hi) in [
        ("pH", ph, PH_RANGE),
        ("Temperature", temp, TEMP_RANGE),
        ("Turbidity", turb, TURBIDITY_RANGE),
        ("Conductivity", cond, CONDUCTIVITY_RANGE),
    ]:
        if value is None:
            errors.append(f"{name} value is required.")
        elif not lo <= value <= hi:
            errors.append(f"{name} must be between {lo:g} and {hi:g}.")
    return errors


def add_sample(sample_id, timestamp, ph, temp, turb, cond):
    """Append one validated sample and save it."""
    df = load_samples()
    row = pd.DataFrame([{
        "sample_id": sample_id.strip(), "timestamp": pd.to_datetime(timestamp),
        "ph": float(ph), "temperature_c": float(temp), "turbidity_raw": float(turb),
        "conductivity_ms_cm": float(cond),
    }])
    save_samples(pd.concat([df, row], ignore_index=True))


def delete_samples(ids):
    df = load_samples()
    save_samples(df[~df["sample_id"].isin(ids)])


def to_csv_bytes(df):
    return df[COLUMNS].to_csv(index=False).encode("utf-8")


def demo_data():
    """Fixed, clearly fake demonstration rows. Never saved to the CSV file."""
    rows = [("DEMO-01", "2025-01-01 09:00", 6.7, 4.0, 2100, 4.8), ("DEMO-02", "2025-01-01 10:00", 6.6, 4.5, 2150, 4.9),
            ("DEMO-03", "2025-01-01 11:00", 6.5, 5.1, 2230, 5.0), ("DEMO-04", "2025-01-01 12:00", 6.3, 6.0, 2400, 5.3),
            ("DEMO-05", "2025-01-01 13:00", 6.1, 7.2, 2600, 5.7)]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

# ======== ML placeholder (no fake predictions) ========

PREDICTIONS_FILE = Path(__file__).resolve().parent / "data" / "predictions.csv"
MODEL_FILE = Path(__file__).resolve().parent / "models" / "milk_model.joblib"

# Fill in with the labels from the team's validated dataset, e.g. ["Category A", "Category B"]
CATEGORIES = []


def model_available():
    return False  # change once a trained, validated model is integrated


def predict(ph, temperature_c, turbidity_raw, conductivity_ms_cm=None):
    """Return {'status','category','confidence'}.
    Confidence must come from the real model (e.g. predict_proba); never invent it."""
    if not model_available():
        return {"status": "No model loaded", "category": None, "confidence": None}
    raise NotImplementedError("Load MODEL_FILE and return the real prediction here.")


def load_prediction_history():
    try:
        return pd.read_csv(PREDICTIONS_FILE)
    except Exception:
        return pd.DataFrame(columns=["sample_id", "timestamp", "ph", "temperature_c",
                                     "turbidity_raw", "conductivity_ms_cm", "predicted_category", "confidence"])

# ======== Dashboard ========
st.set_page_config(page_title="LactoLens · Milk Quality Screening", page_icon="🥛", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Figtree:wght@400;500;600;700&display=swap');
:root { --ink:#1b1e4a; --muted:#5d6192; --line:#cfd3ee; --accent:#4d4cdb; --accent-soft:#e9e9fc; --shadow:#dcdffa; --peach:#f2a65a; --paper:#f5f6fc; }
html, body, .stApp { font-family: 'Figtree', sans-serif; }
.stApp { color: var(--ink); background-color: var(--paper);
    background-image: radial-gradient(ellipse at 92% -8%, rgba(242,166,90,.17), transparent 38%),
        linear-gradient(rgba(77,76,219,.05) 1px, transparent 1px), linear-gradient(90deg, rgba(77,76,219,.05) 1px, transparent 1px);
    background-size: auto, 28px 28px, 28px 28px; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stAppDeployButton"] { visibility: hidden; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none !important; }
.block-container { max-width: 1340px; margin: 0 auto 0 1.2rem; padding: 4.2rem 2rem 4rem; }
h1, h2, h3, h4 { color: var(--ink); font-family: 'Fraunces', serif; letter-spacing: -.02em; font-weight: 600; }
p, label, .stCaption { color: var(--muted); }

/* Top bar: brand + pill navigation */
.brand { display: flex; align-items: center; gap: .7rem; }
.brand .logo { width: 2.5rem; height: 2.5rem; display: grid; place-items: center; border-radius: 13px;
               background: linear-gradient(140deg, #6a69f0, #4d4cdb); box-shadow: 3px 3px 0 var(--peach); }
.brand b { color: var(--ink); font-family: 'Fraunces', serif; font-size: 1.35rem; font-weight: 600; line-height: 1; display: block; }
.brand span { color: var(--muted); font-size: .74rem; }
[data-testid="stRadio"], [data-testid="stRadio"] > div { width: 100%; }
[data-testid="stRadio"] [role="radiogroup"] { gap: .2rem; flex-wrap: nowrap; justify-content: space-between; width: 100%; }
[data-testid="stRadio"] label[data-testid="stRadioOption"], [data-testid="stRadio"] label[data-baseweb="radio"] {
    padding: .48rem .85rem; border-radius: 999px; cursor: pointer; margin: 0; white-space: nowrap;
    border: 1.5px solid transparent; transition: background .15s ease, transform .15s ease; }
[data-testid="stRadio"] label div:not(:has(p)):not(:has(input)) { display: none !important; }
[data-testid="stRadio"] label p { color: var(--ink); font-weight: 600; font-size: .92rem; white-space: nowrap; }
[data-testid="stRadio"] label[data-testid="stRadioOption"]:hover, [data-testid="stRadio"] label[data-baseweb="radio"]:hover { background: var(--accent-soft); transform: translateY(-1px); }
[data-testid="stRadio"] label:has(input:checked) { background: var(--ink); box-shadow: 3px 3px 0 var(--peach); }
[data-testid="stRadio"] label:has(input:checked) p { color: #fff; }
.navline { border: 0; border-top: 2px solid var(--ink); margin: .9rem 0 1.8rem; }

/* Headings and cards */
.ph { margin: 0 0 1.6rem; }
.ph h1 { margin: 0; font-size: clamp(2.1rem, 3.6vw, 2.9rem); line-height: 1.1; font-weight: 600; }
.ph p { margin: .45rem 0 0; color: var(--muted); font-size: 1.03rem; max-width: 64ch; }
.note { color: var(--muted); font-size: .92rem; margin: .4rem 0 .9rem; }
.note b { color: var(--ink); }
.card { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.3rem; margin-bottom: 1.1rem; box-shadow: 5px 5px 0 var(--shadow); }
.card .lb { display: flex; align-items: center; gap: .6rem; color: var(--muted); font-size: .86rem; font-weight: 600; }
.card .ic { width: 2.1rem; height: 2.1rem; display: grid; place-items: center; background: var(--accent-soft); border-radius: 10px; }
.card .vl { color: var(--ink); font-family: 'Fraunces', serif; font-size: 2.1rem; font-weight: 600; margin-top: .5rem; letter-spacing: -.02em;
            font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.card .vl small { font-family: 'Figtree', sans-serif; font-size: .9rem; font-weight: 600; color: #8387b8; margin-left: .3rem; }
.card .sb { color: #8387b8; font-size: .8rem; margin-top: .2rem; }
.sumbar { color: var(--muted); font-size: .92rem; padding-top: .55rem; } .sumbar b { color: var(--ink); }
.empty { text-align: center; padding: 3rem 1.5rem; border: 2px dashed #b4b9e8; border-radius: 16px; background: rgba(255,255,255,.75); color: var(--muted); margin: .5rem 0 1.2rem; }
.empty b { display: block; color: var(--ink); font-family: 'Fraunces', serif; font-size: 1.3rem; font-weight: 600; margin-bottom: .4rem; }

/* Dashboard: latest-sample board with scales, and activity feed */
.board { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 1.4rem 1.6rem; box-shadow: 5px 5px 0 var(--shadow); margin-bottom: 1.1rem; }
.board .top { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: .5rem; margin-bottom: 1.1rem; }
.board .top b { font-family: 'Fraunces', serif; font-size: 1.9rem; font-weight: 600; }
.board .top span { color: var(--muted); font-size: .9rem; }
.gauge { margin: 1.05rem 0 1.2rem; }
.gauge .gh { display: flex; justify-content: space-between; align-items: baseline; font-size: .9rem; color: var(--muted); font-weight: 600; }
.gauge .gh b { color: var(--ink); font-family: 'Fraunces', serif; font-size: 1.45rem; font-weight: 600; font-variant-numeric: tabular-nums; }
.track { position: relative; height: 10px; border-radius: 99px; margin-top: .45rem; }
.track i { position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%; background: #fff; border: 3px solid var(--ink);
           transform: translate(-50%, -50%); box-shadow: 0 1px 0 rgba(0,0,0,.15); }
.track.ph { background: linear-gradient(90deg, #e4572e, #f2a65a, #e8d44d, #7bc96f, #3aa6a0, #4d6fdb, #7a4dc4); }
.track.temp { background: linear-gradient(90deg, #a9d6f5, #f7e3a0, #f2a65a, #e4572e); }
.track.turb { background: linear-gradient(90deg, #eef4ff, #c9cde3, #9aa0c4); }
.track.cond { background: linear-gradient(90deg, #e3f6f1, #7fd1bf, #3aa6a0, #1f6f78); }
.gauge .ends { display: flex; justify-content: space-between; color: #8e92c0; font-size: .74rem; margin-top: .3rem; }
.feed .row { display: flex; align-items: baseline; gap: .7rem; padding: .62rem 0; border-bottom: 1px dashed var(--line); }
.feed .row:last-child { border-bottom: 0; }
.feed .row b { font-family: 'Fraunces', serif; font-size: 1.05rem; min-width: 4.2rem; }
.feed .row span { color: var(--muted); font-size: .84rem; flex: 1; }
.feed .row em { font-style: normal; color: var(--accent); font-weight: 700; font-variant-numeric: tabular-nums; }

/* Inputs and buttons */
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div, div[data-baseweb="textarea"] > div { border-radius: 10px !important; border-color: var(--line) !important; background: #fff !important; }
div[data-baseweb="input"] > div:focus-within, div[data-baseweb="select"] > div:focus-within { border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(77,76,219,.15) !important; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button { border-radius: 10px; font-weight: 700; min-height: 2.65rem; padding: .55rem 1.2rem;
    border: 1.5px solid var(--ink); background: #fff; color: var(--ink); box-shadow: 3px 3px 0 var(--ink); transition: transform .12s ease, box-shadow .12s ease; }
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover { transform: translate(-1px,-1px); box-shadow: 4px 4px 0 var(--ink); color: var(--ink); border-color: var(--ink); }
.stButton > button:active, [data-testid="stFormSubmitButton"] > button:active { transform: translate(2px,2px); box-shadow: 1px 1px 0 var(--ink); }
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] { background: var(--accent); color: #fff; border-color: var(--ink); }
.stButton > button[kind="primary"]:hover { color: #fff; }
.stButton > button:disabled { box-shadow: none; opacity: 1; background: #e4e5f2; color: #4a4d6e; border-color: #9a9db5; cursor: not-allowed; }
.stButton > button:disabled p, .stButton > button:disabled span { color: #4a4d6e !important; }
.stButton > button[kind="primary"]:disabled { background: #e4e5f2; color: #4a4d6e; border-color: #9a9db5; }
[data-testid="stForm"] { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 1.4rem 1.5rem; box-shadow: 5px 5px 0 var(--shadow); }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; background: #fff; box-shadow: 4px 4px 0 var(--shadow); }
[data-testid="stTabs"] [role="tablist"] { gap: .3rem; border-bottom: 1px solid var(--line); }
[data-testid="stTabs"] button[role="tab"] { padding: .6rem 1rem; color: var(--muted); font-weight: 600; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: var(--accent); }
[data-testid="stAlert"] { border-radius: 10px; }
/* Date inputs: same dark field and readable text as the other inputs */
[data-testid="stDateInput"] div[data-baseweb="input"], [data-testid="stDateInput"] div[data-baseweb="base-input"],
[data-testid="stDateInput"] div[data-baseweb="input"] > div { background: #262730 !important; background-color: #262730 !important;
    border-color: #262730 !important; border-radius: 10px !important; box-shadow: none !important; }
[data-testid="stDateInput"] input { color: #fafafa !important; -webkit-text-fill-color: #fafafa !important; background: transparent !important; caret-color: #fafafa; }
[data-testid="stDateInput"] input::placeholder { color: #9a9db5 !important; -webkit-text-fill-color: #9a9db5 !important; opacity: 1; }
[data-testid="stDateInput"] div[data-baseweb="input"] > div:focus-within { border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(77,76,219,.25) !important; }
span[data-baseweb="tag"], span[data-tag] { background-color: var(--accent) !important; border-radius: 8px !important; }
span[data-baseweb="tag"] *, span[data-tag] * { color: #fff !important; fill: #fff !important; }
[class*="st-key-cmp_"] { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 1rem 1.1rem .6rem; box-shadow: 5px 5px 0 var(--shadow); }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: rgba(255,255,255,.8); overflow: hidden; }
@media (max-width: 1100px) { [data-testid="stRadio"] [role="radiogroup"] { flex-wrap: wrap; justify-content: flex-start; } }
@media (max-width: 800px) { .block-container { margin: 0 auto; padding: 4.2rem 1rem 2.5rem; } .card .vl { font-size: 1.7rem; } }
</style>
""", unsafe_allow_html=True)

ACCENT = "#4d4cdb"
PAGES = [":material/dashboard: Dashboard", ":material/sensors: Sensor Monitoring", ":material/add_circle: Add Sample",
         ":material/history: Sample History", ":material/psychology: AI Analysis", ":material/bar_chart: Analytics"]

SENSORS = {
    "pH": ("ph", "🧪", "", "pH sensor"),
    "Temperature": ("temperature_c", "🌡️", "°C", "Temperature sensor"),
    "Turbidity": ("turbidity_raw", "💧", "raw", "Turbidity sensor"),
    "Conductivity": ("conductivity_ms_cm", "⚡", "mS/cm", "Conductivity sensor"),
}
TABLE_COLUMNS = {
    "sample_id": "Sample ID",
    "timestamp": st.column_config.DatetimeColumn("Timestamp", format="DD MMM YYYY, HH:mm"),
    "ph": st.column_config.NumberColumn("pH", format="%.2f"),
    "temperature_c": st.column_config.NumberColumn("Temperature (°C)", format="%.1f"),
    "turbidity_raw": st.column_config.NumberColumn("Turbidity (raw)", format="%.0f"),
    "conductivity_ms_cm": st.column_config.NumberColumn("Conductivity (mS/cm)", format="%.2f"),
}


def header(title, text):
    st.markdown(f'<div class="ph"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def card(icon, label, value, sub="", unit=""):
    small = f"<small>{unit}</small>" if unit else ""
    st.markdown(f'<div class="card"><div class="lb">{f'<span class="ic">{icon}</span>' if icon else ''}{label}</div>'
                f'<div class="vl">{value}{small}</div><div class="sb">{sub}</div></div>', unsafe_allow_html=True)


def stats(items):
    """One panel with several figures side by side."""
    cells = "".join(f'<div class="cell"><div class="lb">{label}</div><div class="vl">{value}'
                    f'{f"<small>{unit}</small>" if unit else ""}</div></div>' for label, value, unit in items)
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def go(page_name):
    st.session_state["nav"] = next(p for p in PAGES if p.endswith(page_name))


def empty_state(message, hint, button_label="Add a sample", target="Add Sample"):
    st.markdown(f'<div class="empty"><b>{message}</b>{hint}</div>', unsafe_allow_html=True)
    st.button(button_label, on_click=go, args=(target,), type="primary")


def show_line(data, col, title, color=None):
    """Line chart (a single point is drawn as a dot, since one point has no line)."""
    st.markdown(f"**{title}**")
    chart = st.line_chart if data["timestamp"].nunique() > 1 else st.scatter_chart
    chart(data, x="timestamp", y=col, color=color or ACCENT, height=300, x_label="Time", y_label=title)


def fmt(df, col, spec):
    return format(df.iloc[-1][col], spec) if not df.empty else "—"


def compare_chart(data, col, decimals):
    """Neat bar chart: value labels on the bars, soft grid, dashed line for the mean of the selection."""
    d = data[["sample_id", "timestamp", col]].sort_values("timestamp").copy()
    d["Recorded"] = d["timestamp"].dt.strftime("%d %b %Y, %H:%M")
    n = len(d)
    order = d["sample_id"].tolist()
    x = alt.X("sample_id:N", sort=order, title=None,
              scale=alt.Scale(paddingInner=0.4, paddingOuter=min(1.0, max(0.2, (6 - n) * 0.3))),
              axis=alt.Axis(labelAngle=0, labelColor="#5d6192", labelFontSize=12, domain=False, ticks=False, labelLimit=90))
    y = alt.Y(f"{col}:Q", title=None, scale=alt.Scale(zero=True, nice=True),
              axis=alt.Axis(gridColor="#e6e8f6", labelColor="#8387b8", domain=False, ticks=False, tickCount=5))
    fmt_spec = f".{decimals}f"
    bars = alt.Chart(d).mark_bar(color=ACCENT, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=x, y=y, tooltip=[alt.Tooltip("sample_id:N", title="Sample"), alt.Tooltip("Recorded:N"),
                           alt.Tooltip(f"{col}:Q", title="Value", format=fmt_spec)])
    labels = alt.Chart(d).mark_text(dy=14, fontSize=12, fontWeight=700, color="#ffffff").encode(
        x=x, y=alt.Y(f"{col}:Q"), text=alt.Text(f"{col}:Q", format=fmt_spec))
    mean_line = alt.Chart(pd.DataFrame({"m": [d[col].mean()]})).mark_rule(
        color="#f2a65a", strokeWidth=2, strokeDash=[6, 4]).encode(y="m:Q")
    chart = (mean_line + bars + labels).properties(height=250, padding={"top": 20, "left": 4, "right": 10, "bottom": 4}) \
        .configure_view(strokeWidth=0).configure(font="Figtree")
    st.altair_chart(chart, width="stretch")


# ---------------- Pages ----------------
def gauge(label, text, value, lo, hi, kind):
    if pd.isna(value):  # older samples saved before conductivity was added
        value, text = lo, "—"
    pos = 0 if hi == lo else min(max((value - lo) / (hi - lo), 0), 1) * 100
    return (f'<div class="gauge"><div class="gh"><span>{label}</span><b>{text}</b></div>'
            f'<div class="track {kind}"><i style="left:{pos:.1f}%"></i></div>'
            f'<div class="ends"><span>{lo:g}</span><span>{hi:g}</span></div></div>')


def page_home(df):
    header("LactoLens", "Milk quality screening from pH, temperature, turbidity and conductivity readings.")
    if df.empty:
        empty_state("No samples yet", "Enter a first reading to get started.")
        return
    last = df.iloc[-1]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(
            f'<div class="board"><div class="top"><b>{last["sample_id"]}</b><span>Latest sample · {last["timestamp"]:%d %b %Y, %H:%M}</span></div>'
            + gauge("pH", f'{last["ph"]:.2f}', last["ph"], PH_RANGE[0], PH_RANGE[1], "ph")
            + gauge("Temperature", f'{last["temperature_c"]:.1f} °C', last["temperature_c"], TEMP_RANGE[0], TEMP_RANGE[1], "temp")
            + gauge("Turbidity (raw)", f'{last["turbidity_raw"]:.0f}', last["turbidity_raw"], TURBIDITY_RANGE[0], TURBIDITY_RANGE[1], "turb")
            + gauge("Conductivity (mS/cm)", f'{last["conductivity_ms_cm"]:.2f}', last["conductivity_ms_cm"], CONDUCTIVITY_RANGE[0], CONDUCTIVITY_RANGE[1], "cond")
            + "</div>", unsafe_allow_html=True)
    with right:
        card("🗂️", "Samples recorded", len(df), "Sensors aren't connected yet; readings are entered by hand.")
        rows = "".join(f'<div class="row"><b>{r.sample_id}</b><span>{r.timestamp:%d %b, %H:%M}</span><em>pH {r.ph:.2f}</em></div>'
                       for r in df.tail(5).iloc[::-1].itertuples())
        st.markdown(f'<div class="card"><div class="lb">Recent activity</div><div class="feed" style="margin-top:.4rem">{rows}</div></div>',
                    unsafe_allow_html=True)
    st.subheader("Trends")
    for tab, (name, (col, icon, unit, label)) in zip(st.tabs(list(SENSORS)), SENSORS.items()):
        with tab:
            show_line(df.tail(30), col, f"{name} ({unit})" if unit else name)


def page_sensors(df):
    header("Sensor Monitoring", "The latest reading and trend for each sensor.")
    if df.empty:
        empty_state("No readings yet", "Save a sample and its readings will show up here.")
        return
    last = df.iloc[-1]
    for (name, (col, icon, unit, label)), area in zip(SENSORS.items(), st.columns(4)):
        with area:
            change = f"{last[col] - df.iloc[-2][col]:+.2f} since previous" if len(df) > 1 else "First reading"
            if pd.isna(last[col]):
                card(icon, label, "—", "No reading recorded for the latest sample", unit)
                continue
            card(icon, label, f"{last[col]:.2f}", f"{last['timestamp']:%d %b %Y, %H:%M} · {change}", unit)
    for tab, (name, (col, icon, unit, label)) in zip(st.tabs(list(SENSORS)), SENSORS.items()):
        with tab:
            show_line(df, col, f"{name} ({unit})" if unit else name)
            comp = df[["sample_id", "timestamp", col]].tail(10).copy()
            comp["change"] = df[col].diff().tail(10)
            comp["from_mean"] = comp[col] - df[col].mean()
            st.caption("Last 10 readings compared with the previous reading and the overall mean")
            st.dataframe(comp.iloc[::-1], hide_index=True, width="stretch", column_config={
                "sample_id": "Sample ID", "timestamp": TABLE_COLUMNS["timestamp"],
                col: st.column_config.NumberColumn(name, format="%.2f"),
                "change": st.column_config.NumberColumn("Change vs previous", format="%+.2f"),
                "from_mean": st.column_config.NumberColumn("Difference from mean", format="%+.2f")})


def page_add(df):
    header("Add Sample", "Enter one set of readings. Each field is checked before it saves.")
    form_col, side_col = st.columns([3, 2])
    with form_col:
        with st.form("sample_form", clear_on_submit=False):
            a, b = st.columns(2)
            next_id = f"S{len(df) + 1:03d}"
            sid = a.text_input("Sample ID", value=next_id, help="Must be unique. The next free number is suggested.")
            d = b.date_input("Date", value=date.today())
            ph = a.number_input("pH value", value=None, step=0.01, format="%.2f", placeholder="0 – 14")
            t = b.time_input("Time", value=datetime.now().time().replace(second=0, microsecond=0))
            temp = a.number_input("Temperature (°C)", value=None, step=0.1, format="%.1f", placeholder="e.g. 4.5")
            turb = b.number_input("Turbidity (raw sensor reading)", value=None, step=1.0, format="%.0f", placeholder="e.g. 2150")
            cond = a.number_input("Conductivity (mS/cm)", value=None, step=0.01, format="%.2f", placeholder="e.g. 5.00")
            submitted = st.form_submit_button("Save Sample", type="primary")
    with side_col:
        st.markdown(f"""<div class="card"><div class="lb">Accepted ranges</div>
        <div class="sb" style="font-size:.88rem;line-height:1.7;margin-top:.5rem">
        pH: {PH_RANGE[0]:g} – {PH_RANGE[1]:g}<br>Temperature: {TEMP_RANGE[0]:g} – {TEMP_RANGE[1]:g} °C<br>
        Turbidity: {TURBIDITY_RANGE[0]:g} – {TURBIDITY_RANGE[1]:g} (raw)<br>
        Conductivity: {CONDUCTIVITY_RANGE[0]:g} – {CONDUCTIVITY_RANGE[1]:g} mS/cm</div></div>""", unsafe_allow_html=True)
        if not df.empty:
            st.caption("Most recent samples")
            st.dataframe(df.tail(3).iloc[::-1][["sample_id", "ph"]], hide_index=True, width="stretch",
                         column_config={"sample_id": "Sample ID", "ph": st.column_config.NumberColumn("pH", format="%.2f")})
    if submitted:
        errors = validate_sample(sid, ph, temp, turb, cond, df["sample_id"].tolist())
        signature = (sid.strip(), ph, temp, turb, cond, str(d), str(t))
        if signature == st.session_state.get("last_saved"):
            errors.append("This exact sample was just saved. Change the Sample ID to add another.")
        if errors:
            for e in errors:
                st.error(e)
        else:
            try:
                add_sample(sid, datetime.combine(d, t), ph, temp, turb, cond)
                st.session_state["last_saved"] = signature
                st.toast(f"Sample {sid.strip()} saved")
                st.success(f"Sample '{sid.strip()}' saved. View it in Sample History.")
            except Exception as ex:
                st.error(f"Could not save the sample: {ex}")


def page_history(df):
    header("Sample History", "Search, sort, export or delete saved samples.")
    if df.empty:
        empty_state("No samples yet", "Saved samples will be listed here.")
        return
    sort_labels = {"sample_id": "Sample ID", "timestamp": "Timestamp", "ph": "pH",
                   "temperature_c": "Temperature", "turbidity_raw": "Turbidity",
                   "conductivity_ms_cm": "Conductivity"}
    with st.container(border=True):
        a, b, c, d = st.columns([2, 1.5, 1.3, 2.4])
        query = a.text_input("Search by Sample ID", placeholder="e.g. S001")
        sort_col = b.selectbox("Sort by", list(sort_labels), index=1, format_func=sort_labels.get)
        ascending = c.selectbox("Order", ["Descending", "Ascending"]) == "Ascending"
        dates = d.date_input("Filter by date", value=[], format="DD/MM/YYYY", help="Pick a start and an end date. Leave empty to show every date.")

    view = df.copy()
    if query:
        view = view[view["sample_id"].str.contains(query, case=False, na=False)]
    if len(dates) == 2:
        view = view[(view["timestamp"].dt.date >= dates[0]) & (view["timestamp"].dt.date <= dates[1])]
    elif len(dates) == 1:
        view = view[view["timestamp"].dt.date == dates[0]]
    view = view.sort_values(sort_col, ascending=ascending)

    left, right = st.columns([4, 1.2])
    left.markdown(f'<div class="sumbar">Showing <b>{len(view)}</b> of <b>{len(df)}</b> samples</div>', unsafe_allow_html=True)
    right.download_button("Export CSV", to_csv_bytes(view), "milk_samples_export.csv", "text/csv", width="stretch")

    records_tab, delete_tab = st.tabs(["Records", "Delete records"])
    with records_tab:
        if view.empty:
            st.info("Nothing matches that search or date range.")
        else:
            st.dataframe(view, column_config=TABLE_COLUMNS, hide_index=True, width="stretch")
    with delete_tab:
        st.caption("Choose records from the current search results. Deleting cannot be undone.")
        to_delete = st.multiselect("Sample IDs to delete", view["sample_id"].tolist())
        confirm = st.checkbox("I understand this permanently deletes the selected records.")
        if st.button("Delete selected", disabled=not (to_delete and confirm)):
            delete_samples(to_delete)
            st.success(f"Deleted {len(to_delete)} record(s).")
            st.rerun()


def page_ai(df):
    header("AI Analysis", "Run a saved sample through the screening model.")
    if df.empty:
        empty_state("No samples to analyse", "Save a sample first.")
    else:
        sid = st.selectbox("Sample to analyse", df["sample_id"].tolist()[::-1])
        row = df[df["sample_id"] == sid].iloc[0]
        c = st.columns(4)
        with c[0]: card("", "pH", f"{row['ph']:.2f}")
        with c[1]: card("", "Temperature", f"{row['temperature_c']:.1f}", unit="°C")
        with c[2]: card("", "Turbidity", f"{row['turbidity_raw']:.0f}", unit="raw")
        with c[3]: card("", "Conductivity", "—" if pd.isna(row["conductivity_ms_cm"]) else f"{row['conductivity_ms_cm']:.2f}", unit="mS/cm")
        if st.button("Run analysis", type="primary", disabled=not model_available()):
            result = predict(row["ph"], row["temperature_c"], row["turbidity_raw"], row["conductivity_ms_cm"])
            if result["category"] is not None:
                st.success(f"Predicted category: {result['category']}")
            if result["confidence"] is not None:
                st.write(f"Confidence: {result['confidence']:.1%}")
    st.subheader("Prediction history")
    hist = load_prediction_history()
    if hist.empty:
        st.caption("No predictions recorded yet.")
    else:
        st.dataframe(hist, hide_index=True, width="stretch")


def page_analytics(df):
    header("Analytics", "pH, temperature, turbidity and conductivity across your saved samples.")
    show_demo = st.checkbox("Include demonstration data (fake, for layout preview only)")
    data = df.assign(source="Experimental")
    if show_demo:
        data = pd.concat([data, demo_data().assign(source="Demonstration")], ignore_index=True)
        st.warning("Demonstration rows (DEMO-xx) are fake and are not saved to your dataset.")
    if data.empty:
        empty_state("Nothing to plot yet", "Charts use your saved samples.")
        return
    c = st.columns(4)
    with c[0]: card("", "Experimental samples", len(df))
    with c[1]: card("", "Mean pH", f"{df['ph'].mean():.2f}" if len(df) else "—")
    with c[2]: card("", "Mean temperature", f"{df['temperature_c'].mean():.1f}" if len(df) else "—", unit="°C" if len(df) else "")
    with c[3]: card("", "Mean conductivity", f"{df['conductivity_ms_cm'].mean():.2f}" if df["conductivity_ms_cm"].notna().any() else "—", unit="mS/cm" if df["conductivity_ms_cm"].notna().any() else "")
    cols = st.columns(2)
    for i, (name, (col, icon, unit, label)) in enumerate(SENSORS.items()):
        with cols[i % 2]:
            show_line(data, col, f"{name} variation ({unit})" if unit else f"{name} variation", color="source")
    with cols[0]:
        per_day = data.assign(day=data["timestamp"].dt.strftime("%Y-%m-%d")).groupby(["day", "source"]).size().reset_index(name="samples")
        st.markdown("**Samples per day**")
        st.bar_chart(per_day, x="day", y="samples", color="source", height=300)
    st.subheader("Compare samples")
    ids = st.multiselect("Choose samples", data["sample_id"].tolist(), default=data["sample_id"].tolist()[-5:])
    if ids:
        picked = data[data["sample_id"].isin(ids)]
        decimals = {"ph": 2, "temperature_c": 1, "turbidity_raw": 0, "conductivity_ms_cm": 2}
        for area, (name, (col, icon, unit, label)) in zip(st.columns(4, gap="medium"), SENSORS.items()):
            with area:
                with st.container(key=f"cmp_{col}"):
                    st.markdown(f"**{name}**" + (f" ({unit})" if unit else ""))
                    st.caption(f"Dashed line: mean of selection, {picked[col].mean():.{decimals[col]}f}")
                    compare_chart(picked, col, decimals[col])


# ---------------- Navigation ----------------
brand_col, nav_col = st.columns([1, 5.6], vertical_alignment="center")
with brand_col:
    st.markdown('<div class="brand"><div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" '
                'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3s6 6.2 6 10.5A6 6 0 0 1 6 13.5C6 9.2 12 3 12 3z"/>'
                '<circle cx="12" cy="13.5" r="2"/></svg></div><div><b>LactoLens</b><span>Milk quality screening</span></div></div>',
                unsafe_allow_html=True)
with nav_col:
    page = st.radio("Navigate", PAGES, key="nav", horizontal=True, label_visibility="collapsed")
st.markdown('<hr class="navline">', unsafe_allow_html=True)
samples = load_samples()

if page.endswith("Dashboard"): page_home(samples)
elif page.endswith("Sensor Monitoring"): page_sensors(samples)
elif page.endswith("Add Sample"): page_add(samples)
elif page.endswith("Sample History"): page_history(samples)
elif page.endswith("AI Analysis"): page_ai(samples)
else: page_analytics(samples)

st.caption("Preliminary screening tool. Not a certified food-safety instrument.")
