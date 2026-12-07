from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="داشبورد تحلیل کمپین بانکی",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/Vazirmatn-font-face.css');
:root { color-scheme: light; }
html, body, [class*="css"], .stMarkdown, p, div, span, label, input, button, textarea {
    font-family: 'Vazirmatn', Tahoma, sans-serif !important;
}
.stApp { background: #f8fafc !important; color: #1e293b !important; }
[data-testid="stMainBlockContainer"], [data-testid="stAppViewContainer"] { direction: rtl; text-align: right; }
.block-container { max-width: 1400px; padding-top: 1.6rem; }
[data-testid="stSidebar"] { background: #f1f5f9 !important; border-left: 1px solid #e2e8f0 !important; }
[data-testid="stSidebarUserContent"] { direction: rtl; text-align: right; padding-top: 1.5rem; }
[data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"] {
    position: fixed !important; top: .6rem !important; z-index: 1000001 !important;
    background: #fff !important; border: 1px solid #cbd5e1 !important; border-radius: 8px !important;
    box-shadow: 0 2px 6px rgba(0,0,0,.08) !important; color: #0f172a !important;
}
[data-testid="stSidebarCollapseButton"] { left: calc(var(--sidebar-width, 21rem) - 3rem) !important; }
[data-testid="collapsedControl"] { left: .6rem !important; }
[data-testid="stSidebarCollapseButton"]:hover, [data-testid="collapsedControl"]:hover { border-color: #00897b !important; color: #00897b !important; }
/* BaseWeb select, multiselect, popover menus: override browser dark-theme defaults. */
[data-baseweb="select"] > div, [data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div { background: #fff !important; color: #1e293b !important; border-color: #cbd5e1 !important; }
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul,
[data-baseweb="menu"], [data-baseweb="popover"] { background: #fff !important; color: #1e293b !important; }
[data-baseweb="popover"] [role="option"], [data-baseweb="menu"] li { color: #1e293b !important; }
[data-baseweb="popover"] [role="option"]:hover, [data-baseweb="menu"] li:hover { background: #f1f5f9 !important; }
[data-baseweb="tag"] { background: #e2e8f0 !important; color: #1e293b !important; }
input, textarea, [data-testid="stNumberInput"] button, [data-testid="stTextInput"] input {
    background: #fff !important; color: #1e293b !important; border-color: #cbd5e1 !important;
}
[data-testid="stTextInput"] input { direction: rtl; text-align: right; border-radius: 8px !important; }
[data-testid="stNumberInput"] input { direction: ltr; text-align: right; }
[data-testid="stSelectbox"], [data-testid="stMultiSelect"], [data-testid="stSlider"] { direction: rtl; }
[data-testid="stDataFrame"], [data-testid="stTable"] { background: #fff !important; color: #1e293b !important; }
[data-testid="stDataFrame"] * { color-scheme: light; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:16px 20px; box-shadow:0 2px 8px rgba(0,0,0,.04); direction:rtl; text-align:right; }
div[data-testid="stMetricLabel"] { font-size:.95rem !important; color:#64748b !important; }
div[data-testid="stMetricValue"] { font-size:1.85rem !important; color:#0f172a !important; font-weight:700; }
[data-testid="stExpander"] { background:#fff; border:1px solid #e2e8f0 !important; border-radius:12px !important; box-shadow:0 2px 6px rgba(0,0,0,.03); }
div.stButton > button, [data-testid="stDownloadButton"] button { background:linear-gradient(135deg,#0d9488,#0f766e); color:#fff !important; border:0; border-radius:9px; font-weight:600; }
[data-testid="stPlotlyChart"] { direction:ltr; }
.rtl-title { direction:rtl; text-align:right; margin: .2rem 0 .55rem; color:#0f172a; font-weight:700; }
.rtl-subheader { direction:rtl; text-align:right; margin: .25rem 0 .45rem; color:#0f172a; font-size:1.25rem; font-weight:650; }
.simulator-card { background:#fff; border:1px solid #cbd5e1; border-radius:14px; padding:18px; margin:12px 0 22px; }

/* Readable RTL typography across Streamlit headings, labels, and controls. */
:root { color-scheme: light; }
.stApp, [data-testid="stAppViewContainer"] { color: #1e293b !important; }
.stApp p, .stApp span, .stApp label, .stApp li, .stApp [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] *, [data-testid="stExpander"] *, [data-baseweb="select"] *,
[data-baseweb="popover"] *, [data-baseweb="menu"] * { color: #334155 !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stExpander"] summary { direction: rtl !important; text-align: right !important; color: #0f172a !important; }
.rtl-title { font-size: 2.6rem !important; font-weight: 800 !important; }
[data-testid="stToolbar"], [data-testid="stHeader"] { background: #e2e8f0 !important; }
[data-testid="stHeader"] { border-bottom: 1px solid #cbd5e1 !important; }
/* Preserve white text only on buttons. Do not apply text rules inside native dataframes. */
div.stButton > button, [data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button { color: #ffffff !important; }

</style>
""", unsafe_allow_html=True)

def section_title(text: str, level: int = 2) -> None:
    tag = "h1" if level == 1 else "h3"
    cls = "rtl-title" if level == 1 else "rtl-subheader"
    st.markdown(f'<{tag} class="{cls}">{text}</{tag}>', unsafe_allow_html=True)

DATA_PATH = Path(__file__).resolve().parent / "bank-additional.csv"

JOB_LABELS = {
    "admin.": "مدیر/اداری (admin.)",
    "blue-collar": "کارگر ساده/فنی (blue-collar)",
    "technician": "تکنسین (technician)",
    "services": "خدماتی (services)",
    "management": "مدیریت (management)",
    "retired": "بازنشسته (retired)",
    "self-employed": "خویش‌فرما (self-employed)",
    "entrepreneur": "کارآفرین (entrepreneur)",
    "unemployed": "بیکار (unemployed)",
    "housemaid": "خانه‌دار (housemaid)",
    "student": "دانشجو (student)",
    "unknown": "نامشخص (unknown)",
}
JOB_VALUES_BY_LABEL = {label: value for value, label in JOB_LABELS.items()}

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path, sep=";")
    data["age"] = pd.to_numeric(data["age"], errors="coerce")
    data["duration"] = pd.to_numeric(data["duration"], errors="coerce")
    return data

section_title("📊 داشبورد تحلیل و پیش‌بینی کمپین بانکی", 1)
st.markdown("<div style='direction:rtl;text-align:right;color:#64748b'>کاوش در رفتار مشتریان و تخمین احتمال سپرده‌گذاری در کمپین بازاریابی تلفنی</div>", unsafe_allow_html=True)
try:
    df = load_data(str(DATA_PATH))
except FileNotFoundError:
    st.error("فایل bank-additional.csv در کنار app.py پیدا نشد.")
    st.stop()

if df.empty or not {"job", "marital", "age", "duration", "y"}.issubset(df.columns):
    st.error("داده خالی است یا ستون‌های لازم در فایل وجود ندارند.")
    st.stop()

with st.sidebar:
    st.header("فیلترها")
    jobs = sorted(df["job"].dropna().astype(str).unique().tolist())
    job_options = [JOB_LABELS.get(job, job) for job in jobs]
    selected_job_labels = st.multiselect("شغل", job_options, default=job_options)
    selected_jobs = [JOB_VALUES_BY_LABEL.get(label, label) for label in selected_job_labels]
    marital_values = sorted(df["marital"].dropna().astype(str).unique().tolist())
    selected_marital = st.multiselect("وضعیت تأهل", marital_values, default=marital_values)
    age_min = int(df["age"].min()) if df["age"].notna().any() else 0
    age_max = int(df["age"].max()) if df["age"].notna().any() else age_min
    age_range = st.slider("بازه سنی", min_value=age_min, max_value=age_max, value=(age_min, age_max))
    query = st.text_input("جست‌وجو در ردیف‌ها", placeholder="مثلاً شغل، ماه یا نتیجه")

filtered_df = df[
    df["job"].astype(str).isin(selected_jobs)
    & df["marital"].astype(str).isin(selected_marital)
    & df["age"].between(age_range[0], age_range[1], inclusive="both")
].copy()
if query.strip():
    mask = filtered_df.astype(str).apply(lambda col: col.str.contains(query.strip(), case=False, na=False, regex=False)).any(axis=1)
    filtered_df = filtered_df.loc[mask].copy()

total = len(filtered_df)
yes_count = int(filtered_df["y"].astype(str).str.lower().eq("yes").sum())
no_count = int(filtered_df["y"].astype(str).str.lower().eq("no").sum())
success = yes_count / total * 100 if total else 0.0
kpis = st.columns(4)
kpis[0].metric("تعداد کل رکوردها", f"{total:,}")
kpis[1].metric("پاسخ بله", f"{yes_count:,}")
kpis[2].metric("پاسخ خیر", f"{no_count:,}")
kpis[3].metric("نرخ موفقیت کلی", f"{success:.1f}%")

# شبیه‌ساز احتمال پاسخ با رگرسیون لجستیک
feature_cols = ["age", "job", "marital", "education", "default", "housing", "loan"]
@st.cache_resource
def train_model(path: str):
    source = pd.read_csv(path, sep=";")
    clean = source[feature_cols + ["y"]].dropna().copy()
    target = clean["y"].astype(str).str.lower().eq("yes").astype(int)
    encoded = pd.get_dummies(clean[feature_cols], drop_first=True)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(encoded, target)
    return model, encoded.columns.tolist()

section_title("🎯 شبیه‌ساز پیش‌بینی احتمال پاسخ مشتری")
st.markdown("<div style='direction:rtl;text-align:right;color:#64748b'>مشخصات مشتری جدید را وارد کنید تا مدل، احتمال ثبت‌نام سپرده (پاسخ «بله») را تخمین بزند. مدت تماس در پیش‌بینی استفاده نمی‌شود.</div>", unsafe_allow_html=True)
try:
    ml_model, encoded_columns = train_model(str(DATA_PATH))
    with st.container():
        sim_cols = st.columns(3)
        with sim_cols[0]:
            sim_age = st.number_input("سن", min_value=18, max_value=100, value=35)
            sim_job = st.selectbox("شغل مشتری", sorted(df["job"].dropna().astype(str).unique()))
            sim_marital = st.selectbox("وضعیت تأهل مشتری", sorted(df["marital"].dropna().astype(str).unique()))
        with sim_cols[1]:
            sim_education = st.selectbox("تحصیلات", sorted(df["education"].dropna().astype(str).unique()))
            sim_default = st.selectbox("سابقه نکول اعتبار", sorted(df["default"].dropna().astype(str).unique()))
            sim_housing = st.selectbox("وام مسکن", sorted(df["housing"].dropna().astype(str).unique()))
        with sim_cols[2]:
            sim_loan = st.selectbox("وام شخصی", sorted(df["loan"].dropna().astype(str).unique()))
            st.markdown("<br>", unsafe_allow_html=True)
            predict_clicked = st.button("تخمین احتمال پاسخ", use_container_width=True)
    if predict_clicked:
        customer = pd.DataFrame([{"age":sim_age,"job":sim_job,"marital":sim_marital,"education":sim_education,"default":sim_default,"housing":sim_housing,"loan":sim_loan}])
        encoded_customer = pd.get_dummies(customer).reindex(columns=encoded_columns, fill_value=0)
        probability = float(ml_model.predict_proba(encoded_customer)[0][1] * 100)
        result_cols = st.columns([1, 2])
        result_cols[0].metric("احتمال برآوردشده پاسخ «بله»", f"{probability:.1f}%")
        if probability >= 50:
            result_cols[1].success("پیش‌بینی مدل: پاسخ مثبت (بله) — احتمال برآوردشده حداقل ۵۰٪ است.")
        else:
            result_cols[1].info("پیش‌بینی مدل: پاسخ منفی (خیر) — احتمال برآوردشده کمتر از ۵۰٪ است.")
    st.markdown("<p style='direction:rtl; text-align:right; color:#64748b; font-size:0.875rem; margin-top:8px;'>این برآورد بر اساس الگوهای داده‌های موجود است و پاسخ واقعی مشتری را تضمین نمی‌کند.</p>", unsafe_allow_html=True)
except (ValueError, KeyError) as error:
    st.error(f"آموزش مدل پیش‌بینی ممکن نشد: {error}")

st.markdown("---")

section_title("📌 نرخ پاسخ بله بر اساس شغل")
if total:
    job_stats = (filtered_df.assign(_yes=filtered_df["y"].astype(str).str.lower().eq("yes"))
                 .groupby("job", dropna=False).agg(تعداد=("_yes", "size"), بله=("_yes", "sum")).reset_index())
    job_stats["نرخ بله"] = job_stats["بله"] / job_stats["تعداد"] * 100
    job_stats["شغل"] = job_stats["job"].fillna("unknown").astype(str).map(lambda job: JOB_LABELS.get(job, job))
    job_stats = job_stats.sort_values("نرخ بله", ascending=True)
    fig1 = px.bar(job_stats, x="نرخ بله", y="شغل", orientation="h", color="نرخ بله",
                  color_continuous_scale="Teal", text=job_stats["نرخ بله"].map(lambda v: f"{v:.1f}%"),
                  custom_data=["تعداد", "بله"], labels={"نرخ بله": "نرخ پاسخ بله (%)", "شغل": "شغل"})
    fig1.update_traces(textposition="outside", cliponaxis=False,
                       hovertemplate="شغل: %{y}<br>نرخ بله: %{x:.1f}%<br>تعداد نمونه: %{customdata[0]}<br>پاسخ بله: %{customdata[1]}<extra></extra>")
    fig1.update_layout(coloraxis_showscale=False, xaxis_range=[0, max(10, float(job_stats["نرخ بله"].max()) * 1.2)],
                        margin=dict(l=15, r=35, t=15, b=15), yaxis_title="", xaxis_title="نرخ پاسخ بله (%)",
                        paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
                        xaxis=dict(gridcolor="#e2e8f0"), yaxis=dict(gridcolor="#e2e8f0"),
                        font=dict(family="Vazirmatn, Tahoma, sans-serif", size=13, color="#1e293b"),
                        title=dict(x=1, xanchor="right", yanchor="top"), hoverlabel=dict(align="right", font=dict(family="Vazirmatn, Tahoma, sans-serif")))
    st.plotly_chart(fig1, use_container_width=True)
else:
    st.info("با فیلترهای فعلی داده‌ای برای نمایش نمودار شغل وجود ندارد.")

section_title("⏱️ نرخ پاسخ بله بر اساس مدت تماس")
if total:
    bins = [-float("inf"), 120, 300, 600, float("inf")]
    labels = ["زیر ۲ دقیقه", "۲ تا ۵ دقیقه", "۵ تا ۱۰ دقیقه", "بالای ۱۰ دقیقه"]
    duration_df = filtered_df.dropna(subset=["duration"]).copy()
    duration_df["بازه مدت تماس"] = pd.cut(duration_df["duration"], bins=bins, labels=labels, right=False)
    duration_stats = (duration_df.assign(_yes=duration_df["y"].astype(str).str.lower().eq("yes"))
                      .groupby("بازه مدت تماس", observed=False).agg(تعداد=("_yes", "size"), بله=("_yes", "sum")).reindex(labels).reset_index())
    duration_stats["نرخ بله"] = duration_stats.apply(lambda r: r["بله"] / r["تعداد"] * 100 if r["تعداد"] else 0, axis=1)
    fig2 = px.bar(duration_stats, x="بازه مدت تماس", y="نرخ بله", color="نرخ بله", color_continuous_scale="Teal",
                  text=duration_stats["نرخ بله"].map(lambda v: f"{v:.1f}%"), custom_data=["تعداد", "بله"],
                  labels={"نرخ بله": "نرخ پاسخ بله (%)", "بازه مدت تماس": "مدت تماس"})
    fig2.update_traces(textposition="outside", cliponaxis=False,
                       hovertemplate="مدت تماس: %{x}<br>نرخ بله: %{y:.1f}%<br>تعداد نمونه: %{customdata[0]}<br>پاسخ بله: %{customdata[1]}<extra></extra>")
    fig2.update_layout(coloraxis_showscale=False, yaxis_range=[0, max(10, float(duration_stats["نرخ بله"].max()) * 1.2)],
                        margin=dict(l=15, r=15, t=15, b=15), yaxis_title="نرخ پاسخ بله (%)", xaxis_title="",
                        paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
                        xaxis=dict(gridcolor="#e2e8f0"), yaxis=dict(gridcolor="#e2e8f0"),
                        font=dict(family="Vazirmatn, Tahoma, sans-serif", size=13, color="#1e293b"),
                        title=dict(x=1, xanchor="right", yanchor="top"), hoverlabel=dict(align="right", font=dict(family="Vazirmatn, Tahoma, sans-serif")))
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("با فیلترهای فعلی داده‌ای برای نمایش نمودار مدت تماس وجود ندارد.")

section_title("💡 نکات آماری و بینش‌های تحلیلی")
if total == 0:
    st.info("پس از اعمال فیلترها رکوردی باقی نمانده است؛ برای مشاهده بینش‌ها فیلترها را گسترش دهید.")
else:
    st.markdown(f"<p style='direction:rtl; text-align:right; color:#1e293b; margin-bottom:6px;'>در مجموعه فیلترشده، {yes_count:,} پاسخ بله از {total:,} رکورد ثبت شده است (نرخ {success:.1f}٪).</p>", unsafe_allow_html=True)
    if total < 30:
        st.markdown(f"<p style='direction:rtl; text-align:right; color:#1e293b; margin-bottom:6px;'>حجم نمونه کم است ({total:,} رکورد)؛ نرخ‌ها ممکن است ناپایدار باشند و باید با احتیاط تفسیر شوند.</p>", unsafe_allow_html=True)
    else:
        st.markdown(f"<p style='direction:rtl; text-align:right; color:#1e293b; margin-bottom:6px;'>حجم نمونه برای این جمع‌بندی {total:,} رکورد است.</p>", unsafe_allow_html=True)
    valid_duration = filtered_df.dropna(subset=["duration"])
    if len(valid_duration) >= 30:
        med_yes = valid_duration.loc[valid_duration["y"].astype(str).str.lower().eq("yes"), "duration"].median()
        med_no = valid_duration.loc[valid_duration["y"].astype(str).str.lower().eq("no"), "duration"].median()
        if pd.notna(med_yes) and pd.notna(med_no):
            st.markdown(f"<p style='direction:rtl; text-align:right; color:#1e293b; margin-bottom:6px;'>میانه مدت تماس در {yes_count:,} پاسخ بله واجد مدت تماس: {med_yes:.0f} ثانیه؛ در پاسخ‌های خیر: {med_no:.0f} ثانیه (بر پایه {len(valid_duration):,} تماس دارای مدت ثبت‌شده).</p>", unsafe_allow_html=True)
    else:
        st.markdown(f"<p style='direction:rtl; text-align:right; color:#1e293b; margin-bottom:6px;'>برای مقایسه مدت تماس فقط {len(valid_duration):,} رکورد دارای مدت ثبت‌شده وجود دارد؛ برای جمع‌بندی پایدار، نمونه بیشتری لازم است.</p>", unsafe_allow_html=True)
st.markdown("<p style='direction:rtl; text-align:right; color:#64748b; font-size:0.875rem; margin-top:8px;'>مدت تماس پس از پایان تماس ثبت می‌شود؛ بنابراین رابطه مشاهده‌شده میان مدت تماس و پاسخ، همبستگی توصیفی است و نشان‌دهنده رابطه علّی نیست.</p>", unsafe_allow_html=True)

with st.expander("📋 مشاهده جدول داده‌ها و دانلود فایل فیلترشده"):
    st.download_button("📥 دانلود فایل CSV فیلترشده", data=filtered_df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="filtered_bank_data.csv", mime="text/csv", disabled=(total == 0))
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)
