"""AI-Based Milk Quality Screening Using Multisensor Data - Streamlit dashboard.
Single-file version: only this file is needed. A data/ folder is created automatically next to it."""
from datetime import date, datetime

import pandas as pd
from pathlib import Path
import streamlit as st



# ======== Data handling (CSV storage) ========

DATA_FILE = Path(__file__).resolve().parent / "data" / "milk_samples.csv"
COLUMNS = ["sample_id", "timestamp", "ph", "temperature_c", "turbidity_raw"]
NUMERIC = ["ph", "temperature_c", "turbidity_raw"]

# Limits used for validation (change these to match your hardware)
PH_RANGE = (0.0, 14.0)
TEMP_RANGE = (0.0, 100.0)
TURBIDITY_RANGE = (0.0, 4095.0)  # ESP32 12-bit ADC raw value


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


def validate_sample(sample_id, ph, temp, turb, existing_ids):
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
    ]:
        if value is None:
            errors.append(f"{name} value is required.")
        elif not lo <= value <= hi:
            errors.append(f"{name} must be between {lo:g} and {hi:g}.")
    return errors


def add_sample(sample_id, timestamp, ph, temp, turb):
    """Append one validated sample and save it."""
    df = load_samples()
    row = pd.DataFrame([{
        "sample_id": sample_id.strip(), "timestamp": pd.to_datetime(timestamp),
        "ph": float(ph), "temperature_c": float(temp), "turbidity_raw": float(turb),
    }])
    save_samples(pd.concat([df, row], ignore_index=True))


def delete_samples(ids):
    df = load_samples()
    save_samples(df[~df["sample_id"].isin(ids)])


def to_csv_bytes(df):
    return df[COLUMNS].to_csv(index=False).encode("utf-8")


def demo_data():
    """Fixed, clearly fake demonstration rows. Never saved to the CSV file."""
    rows = [("DEMO-01", "2025-01-01 09:00", 6.7, 4.0, 2100), ("DEMO-02", "2025-01-01 10:00", 6.6, 4.5, 2150),
            ("DEMO-03", "2025-01-01 11:00", 6.5, 5.1, 2230), ("DEMO-04", "2025-01-01 12:00", 6.3, 6.0, 2400),
            ("DEMO-05", "2025-01-01 13:00", 6.1, 7.2, 2600)]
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


def predict(ph, temperature_c, turbidity_raw):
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
                                     "turbidity_raw", "predicted_category", "confidence"])

# ======== Dashboard ========
st.set_page_config(page_title="AI-Based Milk Quality Screening", page_icon="🥛", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --ink: #142b3d;
    --muted: #698092;
    --line: #e1eaf0;
    --blue: #176b87;
    --blue-dark: #10546d;
    --mint: #e7f5f1;
    --surface: #ffffff;
    --canvas: #f4f8fa;
}
html, body, .stApp {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background:
        radial-gradient(ellipse at 85% 0%, rgba(194, 230, 224, .38), transparent 32%),
        linear-gradient(145deg, #f8fbfc 0%, #f1f6f8 55%, #edf4f6 100%);
    color: var(--ink);
}
header[data-testid="stHeader"] { background: rgba(248,251,252,.72); }
#MainMenu, footer, [data-testid="stAppDeployButton"] { visibility: hidden; }
.block-container {
    max-width: 1320px;
    padding: 2.6rem 3rem 4rem;
}
h1, h2, h3, h4 {
    color: var(--ink);
    font-family: 'Manrope', sans-serif;
    letter-spacing: -.035em;
}
h1 { font-weight: 800; }
h2, h3 { font-weight: 700; }
p, label, .stCaption { color: var(--muted); }

/* Sidebar and navigation */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102f43 0%, #123d50 100%);
    border-right: 0;
}
[data-testid="stSidebar"] > div:first-child { padding: 1.6rem 1rem; }
[data-testid="stSidebar"] .brand {
    display: flex; align-items: center; gap: .8rem;
    padding: .35rem .45rem 1.55rem;
    margin-bottom: 1.1rem;
    border-bottom: 1px solid rgba(255,255,255,.13);
}
.brand .logo {
    width: 2.8rem; height: 2.8rem; display: grid; place-items: center;
    border-radius: 15px; background: rgba(255,255,255,.13);
    font-size: 1.55rem; box-shadow: inset 0 0 0 1px rgba(255,255,255,.12);
}
.brand b {
    color: #fff; font-family: 'Manrope', sans-serif;
    font-size: 1.04rem; line-height: 1.2; display: block;
}
.brand span { color: #b4d1d9; font-size: .76rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] .stCaption { color: #a9c2cc; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: .38rem; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    width: 100%; padding: .72rem .85rem; border-radius: 12px;
    cursor: pointer; transition: background .18s ease, transform .18s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255,255,255,.09); transform: translateX(2px);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(100deg, #2186a0, #1a718c);
    box-shadow: 0 7px 18px rgba(4,20,29,.18);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #fff; font-weight: 700;
}

/* Page heading */
.ph { margin: 0 0 1.8rem; padding: 0 0 1.35rem; border-bottom: 1px solid var(--line); }
.ph h1 {
    margin: 0; font-size: clamp(1.8rem, 3vw, 2.35rem);
    font-weight: 800; line-height: 1.18;
}
.ph p { margin: .55rem 0 0; color: #718797; font-size: 1rem; max-width: 68ch; }

/* Summary cards */
.card {
    position: relative; overflow: hidden;
    background: rgba(255,255,255,.92);
    border: 1px solid rgba(219,231,237,.95);
    border-radius: 18px; padding: 1.25rem 1.35rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(30,69,86,.045);
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.card:before {
    content: ""; position: absolute; inset: 0 auto 0 0; width: 3px;
    background: linear-gradient(180deg, #2c9a9a, #4b8fb4);
    opacity: .85;
}
.card:hover { transform: translateY(-2px); box-shadow: 0 13px 30px rgba(30,69,86,.09); border-color: #cbdde5; }
.card .lb {
    display: flex; align-items: center; gap: .62rem;
    color: #6b8291; font-size: .86rem; font-weight: 600;
}
.card .ic {
    width: 2.15rem; height: 2.15rem; display: grid; place-items: center;
    background: #eaf5f4; border: 1px solid #dcefeb;
    border-radius: 11px; font-size: 1rem;
}
.card .vl {
    color: #17394c; font-family: 'Manrope', sans-serif;
    font-size: 2rem; font-weight: 800; margin-top: .6rem;
    letter-spacing: -.045em; font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere;
}
.card .vl small { font-size: .9rem; font-weight: 600; color: #7b929f; margin-left: .3rem; letter-spacing: 0; }
.card .sb { color: #8a9ca7; font-size: .79rem; margin-top: .25rem; }
.chip {
    display: inline-flex; align-items: center; gap: .5rem;
    padding: .42rem .85rem; border-radius: 99px;
    background: #fff; border: 1px solid #dce9e9;
    color: #557681; font-size: .8rem; font-weight: 600;
    box-shadow: 0 3px 10px rgba(30,69,86,.035);
}
.dot { width: 8px; height: 8px; border-radius: 50%; background: #d9a34a; box-shadow: 0 0 0 3px #fbf1df; }
.empty {
    text-align: center; padding: 3.2rem 1.5rem;
    border: 1.5px dashed #c6d9df; border-radius: 20px;
    background: rgba(255,255,255,.72); color: #6c8290;
    margin: .5rem 0 1.2rem;
}
.empty b {
    display: block; color: #1d4355;
    font-family: 'Manrope', sans-serif; font-size: 1.18rem; margin-bottom: .45rem;
}

/* Forms, controls and buttons */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] > div {
    border-radius: 11px !important; border-color: #d8e4e9 !important;
    background: #fff !important;
}
div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="textarea"] > div:focus-within {
    border-color: #31849a !important; box-shadow: 0 0 0 3px rgba(49,132,154,.12) !important;
}
.stButton > button, .stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
    border-radius: 11px; font-weight: 700; padding: .58rem 1.2rem;
    min-height: 2.65rem; border: 1px solid #d8e5e9;
    transition: transform .16s ease, box-shadow .16s ease, background .16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-1px); box-shadow: 0 7px 16px rgba(25,75,92,.11);
}
[data-testid="stFormSubmitButton"] > button[kind="primary"],
.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #176b87, #21899a);
    border-color: #176b87; color: #fff;
}
[data-testid="stForm"] {
    background: rgba(255,255,255,.92); border: 1px solid #e0e9ed;
    border-radius: 18px; padding: 1.45rem 1.5rem;
    box-shadow: 0 8px 24px rgba(30,69,86,.045);
}
[data-testid="stDataFrame"] {
    border: 1px solid #e0e9ed; border-radius: 14px;
    overflow: hidden; background: #fff;
}
[data-testid="stTabs"] [role="tablist"] {
    gap: .35rem; border-bottom: 1px solid #dce7eb;
}
[data-testid="stTabs"] button[role="tab"] {
    border-radius: 10px 10px 0 0; padding: .65rem 1rem;
    color: #6b8291; font-weight: 600;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #176b87; border-bottom-color: #21899a;
}
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stExpander"] {
    border: 1px solid #e0e9ed; border-radius: 13px; background: rgba(255,255,255,.7);
}
hr { border-color: #e1eaee; }
.stPlotlyChart, [data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {
    border-radius: 15px;
}
@media (max-width: 800px) {
    .block-container { padding: 1.5rem 1rem 2.5rem; }
    .ph { margin-bottom: 1.25rem; }
    .card { padding: 1rem; border-radius: 15px; }
    .card .vl { font-size: 1.65rem; }
}
[data-testid="stExpander"] summary {
    display: flex !important;
    align-items: center !important;
    gap: 12px !important;
    padding: 14px 18px !important;
}

[data-testid="stExpander"] summary p {
    margin: 0 !important;
    line-height: 1.5 !important;
    color: #17394c !important;
    font-weight: 600 !important;
}

[data-testid="stExpander"] summary svg {
    flex-shrink: 0 !important;
}

[data-testid="stExpander"] {
    overflow: hidden !important;
}
</style>
""",unsafe_allow_html=True)

SENSORS = {
    "pH": ("ph", "🧪", "", "pH sensor"),
    "Temperature": ("temperature_c", "🌡️", "°C", "Temperature sensor"),
    "Turbidity": ("turbidity_raw", "💧", "raw", "Turbidity sensor"),
}
TABLE_COLUMNS = {
    "sample_id": "Sample ID",
    "timestamp": st.column_config.DatetimeColumn("Timestamp", format="DD MMM YYYY, HH:mm"),
    "ph": st.column_config.NumberColumn("pH", format="%.2f"),
    "temperature_c": st.column_config.NumberColumn("Temperature (°C)", format="%.1f"),
    "turbidity_raw": st.column_config.NumberColumn("Turbidity (raw)", format="%.0f"),
}


def header(title, text):
    st.markdown(f'<div class="ph"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def card(icon, label, value, sub="", unit=""):
    small = f"<small>{unit}</small>" if unit else ""
    st.markdown(f'<div class="card"><div class="lb"><span class="ic">{icon}</span>{label}</div>'
                f'<div class="vl">{value}{small}</div><div class="sb">{sub}</div></div>', unsafe_allow_html=True)


def go(page_name):
    st.session_state["nav"] = page_name


def empty_state(message, hint, button_label="Add a sample", target="➕ Add Sample"):
    st.markdown(f'<div class="empty"><b>{message}</b>{hint}</div>', unsafe_allow_html=True)
    st.button(button_label, on_click=go, args=(target,), type="primary")


def show_line(data, col, title, color=None):
    """Line chart (a single point is drawn as a dot, since one point has no line)."""
    st.markdown(f"**{title}**")
    chart = st.line_chart if data["timestamp"].nunique() > 1 else st.scatter_chart
    chart(data, x="timestamp", y=col, color=color, height=300, x_label="Time", y_label=title)


def fmt(df, col, spec):
    return format(df.iloc[-1][col], spec) if not df.empty else "—"


# ---------------- Pages ----------------
def page_home(df):
    header("AI-Based Milk Quality Screening",
           "Preliminary milk quality monitoring using multisensor data and AI.")
    if df.empty:
        empty_state("No samples recorded yet", "Add your first pH, temperature and turbidity reading to start the dashboard.")
        return
    last = df.iloc[-1]
    a, b = st.columns([1, 2])
    with a:
        card("🗂️", "Total samples", len(df), "recorded so far")
    with b:
        card("🕒", "Latest sample", last["sample_id"], f"{last['timestamp']:%d %b %Y, %H:%M}")
    c = st.columns(3)
    with c[0]: card("🧪", "Latest pH", fmt(df, "ph", ".2f"))
    with c[1]: card("🌡️", "Latest temperature", fmt(df, "temperature_c", ".1f"), unit="°C")
    with c[2]: card("💧", "Latest turbidity", fmt(df, "turbidity_raw", ".0f"), unit="raw")
    st.markdown('<span class="chip"><span class="dot"></span>Sensors not connected · readings entered manually</span>',
                unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Recent samples")
        st.dataframe(df.tail(5).iloc[::-1], column_config=TABLE_COLUMNS, hide_index=True, width="stretch")
    with right:
        st.subheader("pH trend")
        show_line(df.tail(20), "ph", "pH")


def page_sensors(df):
    header("Sensor Monitoring", "Latest readings and history for the three primary sensors.")
    if df.empty:
        empty_state("No sensor readings yet", "Save a sample to see live-style cards, trend charts and comparisons here.")
        return
    last = df.iloc[-1]
    for (name, (col, icon, unit, label)), area in zip(SENSORS.items(), st.columns(3)):
        with area:
            change = f"{last[col] - df.iloc[-2][col]:+.2f} since previous" if len(df) > 1 else "First reading"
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
    header("Add Sample", "Enter one set of sensor readings. Every field is checked before it is saved.")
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
            submitted = st.form_submit_button("Save Sample", type="primary")
    with side_col:
        st.markdown(f"""<div class="card"><div class="lb"><span class="ic">✅</span>Accepted ranges</div>
        <div class="sb" style="font-size:.88rem;line-height:1.7;margin-top:.5rem">
        pH: {PH_RANGE[0]:g} – {PH_RANGE[1]:g}<br>Temperature: {TEMP_RANGE[0]:g} – {TEMP_RANGE[1]:g} °C<br>
        Turbidity: {TURBIDITY_RANGE[0]:g} – {TURBIDITY_RANGE[1]:g} (raw)</div></div>""", unsafe_allow_html=True)
        if not df.empty:
            st.caption("Most recent samples")
            st.dataframe(df.tail(3).iloc[::-1][["sample_id", "ph"]], hide_index=True, width="stretch",
                         column_config={"sample_id": "Sample ID", "ph": st.column_config.NumberColumn("pH", format="%.2f")})
    if submitted:
        errors = validate_sample(sid, ph, temp, turb, df["sample_id"].tolist())
        signature = (sid.strip(), ph, temp, turb, str(d), str(t))
        if signature == st.session_state.get("last_saved"):
            errors.append("This exact sample was just saved. Change the Sample ID to add another.")
        if errors:
            for e in errors:
                st.error(e)
        else:
            try:
                add_sample(sid, datetime.combine(d, t), ph, temp, turb)
                st.session_state["last_saved"] = signature
                st.toast(f"Sample {sid.strip()} saved", icon="✅")
                st.success(f"Sample '{sid.strip()}' saved. View it in Sample History.")
            except Exception as ex:
                st.error(f"Could not save the sample: {ex}")


def page_history(df):
    header("Sample History", "Search, filter, sort, export or delete saved samples.")
    if df.empty:
        empty_state("No samples saved yet", "Saved samples will appear here, ready to search and export.")
        return
    a, b, c = st.columns([2, 2, 2])
    query = a.text_input("Search by Sample ID", placeholder="e.g. S001")
    use_date = b.checkbox("Filter by date")
    dates = b.date_input("Date range", value=(df["timestamp"].min().date(), df["timestamp"].max().date())) if use_date else None
    sort_col = c.selectbox("Sort by", COLUMNS, index=1, format_func=lambda x: {"sample_id": "Sample ID", "timestamp": "Timestamp",
                           "ph": "pH", "temperature_c": "Temperature", "turbidity_raw": "Turbidity"}[x])
    ascending = c.radio("Order", ["Newest / highest first", "Oldest / lowest first"], horizontal=True) == "Oldest / lowest first"

    view = df.copy()
    if query:
        view = view[view["sample_id"].str.contains(query, case=False, na=False)]
    if use_date and isinstance(dates, tuple) and len(dates) == 2:
        view = view[(view["timestamp"].dt.date >= dates[0]) & (view["timestamp"].dt.date <= dates[1])]
    view = view.sort_values(sort_col, ascending=ascending)
    top = st.columns([4, 1])
    top[0].caption(f"Showing {len(view)} of {len(df)} samples")
    top[1].download_button("Export CSV", to_csv_bytes(view), "milk_samples_export.csv", "text/csv", width="stretch")
    if view.empty:
        st.info("No samples match your search or date filter. Clear them to see all records.")
    else:
        st.dataframe(view, column_config=TABLE_COLUMNS, hide_index=True, width="stretch")
    with st.expander("Delete records"):
        to_delete = st.multiselect("Select Sample IDs to delete", view["sample_id"].tolist())
        confirm = st.checkbox("I understand this permanently deletes the selected records.")
        if st.button("Delete selected", disabled=not (to_delete and confirm)):
            delete_samples(to_delete)
            st.success(f"Deleted {len(to_delete)} record(s).")
            st.rerun()


def page_ai(df):
    header("AI Analysis", "Preliminary screening results from the machine-learning model.")
    st.write("**Output categories:**", ", ".join(CATEGORIES) if CATEGORIES
             else "none configured yet (set `CATEGORIES` in `app.py` from your validated dataset)")
    if df.empty:
        empty_state("No samples to analyse", "Save a sample first, then select it here.")
    else:
        sid = st.selectbox("Sample to analyse", df["sample_id"].tolist()[::-1])
        row = df[df["sample_id"] == sid].iloc[0]
        c = st.columns(3)
        with c[0]: card("🧪", "pH", f"{row['ph']:.2f}")
        with c[1]: card("🌡️", "Temperature", f"{row['temperature_c']:.1f}", unit="°C")
        with c[2]: card("💧", "Turbidity", f"{row['turbidity_raw']:.0f}", unit="raw")
        if st.button("Run analysis", type="primary", disabled=not model_available()):
            result = predict(row["ph"], row["temperature_c"], row["turbidity_raw"])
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
    header("Analytics", "How pH, temperature and turbidity vary across your recorded samples.")
    show_demo = st.checkbox("Include demonstration data (fake, for layout preview only)")
    data = df.assign(source="Experimental")
    if show_demo:
        data = pd.concat([data, demo_data().assign(source="Demonstration")], ignore_index=True)
        st.warning("Demonstration rows (DEMO-xx) are fake and are not saved to your dataset.")
    if data.empty:
        empty_state("Nothing to plot yet", "Charts are built from your saved samples.")
        return
    c = st.columns(3)
    with c[0]: card("🗂️", "Experimental samples", len(df))
    with c[1]: card("🧪", "Mean pH", f"{df['ph'].mean():.2f}" if len(df) else "—")
    with c[2]: card("🌡️", "Mean temperature", f"{df['temperature_c'].mean():.1f}" if len(df) else "—", unit="°C" if len(df) else "")
    cols = st.columns(2)
    for i, (name, (col, icon, unit, label)) in enumerate(SENSORS.items()):
        with cols[i % 2]:
            show_line(data, col, f"{name} variation ({unit})" if unit else f"{name} variation", color="source")
    with cols[1]:
        per_day = data.assign(day=data["timestamp"].dt.strftime("%Y-%m-%d")).groupby(["day", "source"]).size().reset_index(name="samples")
        st.markdown("**Samples per day**")
        st.bar_chart(per_day, x="day", y="samples", color="source", height=300)
    st.subheader("Compare samples")
    ids = st.multiselect("Choose samples", data["sample_id"].tolist(), default=data["sample_id"].tolist()[-5:])
    if ids:
        picked = data[data["sample_id"].isin(ids)]
        for area, (name, (col, icon, unit, label)) in zip(st.columns(3), SENSORS.items()):
            with area:
                st.markdown(f"**{name}**")
                st.bar_chart(picked, x="sample_id", y=col, height=240)


# ---------------- Navigation ----------------
PAGES = ["🏠 Dashboard", "📡 Sensor Monitoring", "➕ Add Sample", "🗃️ Sample History", "🤖 AI Analysis", "📈 Analytics"]
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">🥛</div><div><b>Milk Quality</b><span>Multisensor screening</span></div></div>',
                unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
    st.caption("Preliminary screening tool. Not a certified food-safety instrument.")
samples = load_samples()

if page.endswith("Dashboard"): page_home(samples)
elif page.endswith("Sensor Monitoring"): page_sensors(samples)
elif page.endswith("Add Sample"): page_add(samples)
elif page.endswith("Sample History"): page_history(samples)
elif page.endswith("AI Analysis"): page_ai(samples)
else: page_analytics(samples)
