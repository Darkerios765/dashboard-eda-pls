from pathlib import Path
from html import escape
from io import BytesIO

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Cerita Data | PLS Regression",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
PREDICTORS = [f"Q{i}" for i in range(1, 11)]
TARGET = "Q15"
REQUIRED_COLS = PREDICTORS + [TARGET]


# =========================================================
# TEMA VISUAL
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #203238;
        --muted: #6B7C80;
        --green: #2D6A5B;
        --green-dark: #1D4D43;
        --mint: #E8F2EC;
        --cream: #F7F7F1;
        --orange: #D58B50;
        --line: #E4E9E2;
        --white: #FFFFFF;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp { background: #F6F7F2; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(246,247,242,.86); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #214F46 0%, #183D38 100%);
    }
    [data-testid="stSidebar"] * { color: #F2F7F3 !important; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        background: rgba(255,255,255,.08);
        border: 1px dashed rgba(255,255,255,.45);
    }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }
    [data-testid="stSidebar"] small { color: #D1E0D9 !important; }

    .block-container { padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1450px; }
    h1, h2, h3, h4 { font-family: 'Manrope', sans-serif !important; color: var(--ink); }
    h2 { letter-spacing: -.5px; }
    h3 { letter-spacing: -.25px; }

    .hero {
        background: linear-gradient(115deg, #E6F0E9 0%, #F6F0E6 100%);
        border: 1px solid #E1E9DF;
        border-radius: 24px;
        padding: 27px 31px 25px 31px;
        margin: 0 0 24px 0;
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: ""; position: absolute; width: 230px; height: 230px;
        border-radius: 50%; background: rgba(45,106,91,.07);
        right: -55px; top: -95px;
    }
    .eyebrow {
        color: #47796B; font-size: .72rem; font-weight: 700;
        letter-spacing: 1.7px; text-transform: uppercase; margin-bottom: 8px;
    }
    .hero h1 {
        color: #203D36; font-size: 2.05rem; line-height: 1.2;
        font-weight: 800; margin: 0 0 8px 0;
    }
    .hero p { color: #5F726C; font-size: 1rem; margin: 0; max-width: 850px; }
    .hero-pill {
        display: inline-block; margin: 15px 7px 0 0; padding: 5px 11px;
        border-radius: 30px; background: rgba(255,255,255,.72);
        border: 1px solid rgba(45,106,91,.13); color: #3F6B60;
        font-size: .77rem; font-weight: 600;
    }
    .section-kicker {
        color: #4C796D; font-size: .73rem; font-weight: 700;
        letter-spacing: 1.25px; text-transform: uppercase; margin: 20px 0 6px 0;
    }
    .section-title { font-family: 'Manrope', sans-serif; color: #263D38;
        font-size: 1.25rem; font-weight: 800; margin: 0 0 12px 0; }
    .soft-card {
        background: #FFFFFF; border: 1px solid #E7EBE4; border-radius: 17px;
        padding: 17px 18px; box-shadow: 0 5px 18px rgba(34,60,50,.035);
        min-height: 104px;
    }
    .metric-label { color: #71817B; font-size: .78rem; font-weight: 600; margin-bottom: 6px; }
    .metric-value { color: #244D43; font-family: 'Manrope', sans-serif;
        font-size: 1.75rem; line-height: 1.15; font-weight: 800; }
    .metric-note { color: #87938E; font-size: .75rem; margin-top: 7px; line-height: 1.35; }
    .story-card {
        background: #FFFFFF; border: 1px solid #E7EBE4; border-radius: 17px;
        padding: 18px 19px; height: 100%;
    }
    .story-number { color: #D58B50; font-family: 'Manrope', sans-serif;
        font-size: .8rem; font-weight: 800; letter-spacing: 1px; }
    .story-card h4 { margin: 7px 0 6px 0; font-size: 1rem; color: #29483F; }
    .story-card p { color: #71817B; font-size: .86rem; line-height: 1.55; margin: 0; }
    .insight {
        background: #EAF2EC; border: 1px solid #DCE9DF; border-left: 4px solid #4E8975;
        border-radius: 12px; padding: 14px 17px; color: #34564B;
        line-height: 1.55; margin: 9px 0 14px 0;
    }
    .warm-note {
        background: #FBF0E5; border: 1px solid #F2E0CC; border-left: 4px solid #D58B50;
        border-radius: 12px; padding: 13px 16px; color: #765638;
        line-height: 1.55; margin: 9px 0 14px 0;
    }
    .tag {
        display: inline-block; background: #EDF3EE; color: #446B5D;
        border: 1px solid #DDE8E0; padding: 5px 10px; border-radius: 9px;
        margin: 3px 5px 3px 0; font-size: .78rem; font-weight: 600;
    }
    .small-muted { color: #81908A; font-size: .8rem; line-height: 1.5; }
    div[data-testid="stDataFrame"] { border: 1px solid #E5EAE3; border-radius: 12px; overflow: hidden; }
    div[data-testid="stDownloadButton"] button {
        border-radius: 10px; border: 1px solid #B8D1C3; color: #285A4B;
        background: #EDF5EF; font-weight: 700;
    }
    div[data-testid="stDownloadButton"] button:hover { border-color: #5D947D; color: #204A3E; }
    .footer {
        border-top: 1px solid #E3E9E2; margin-top: 36px; padding-top: 14px;
        color: #89958F; font-size: .76rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# FUNGSI BANTU
# =========================================================
def card(label: str, value: str, note: str = ""):
    st.markdown(
        f"""
        <div class="soft-card">
            <div class="metric-label">{escape(str(label))}</div>
            <div class="metric-value">{escape(str(value))}</div>
            <div class="metric-note">{escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(eyebrow: str, title: str):
    st.markdown(
        f'<div class="section-kicker">{escape(eyebrow)}</div>'
        f'<div class="section-title">{escape(title)}</div>',
        unsafe_allow_html=True,
    )


def story_step(number: str, title: str, description: str):
    st.markdown(
        f"""
        <div class="story-card">
            <div class="story-number">{escape(number)}</div>
            <h4>{escape(title)}</h4>
            <p>{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def read_uploaded_csv(file_bytes: bytes):
    return pd.read_csv(BytesIO(file_bytes), sep=";", encoding="utf-8-sig")


def load_default_csv():
    """Cari data_cleaned.csv di folder aplikasi; dukung juga nama salinan data_cleaned(...).csv."""
    exact = BASE_DIR / "data_cleaned.csv"
    candidates = [exact] if exact.exists() else []
    if not candidates:
        candidates = sorted(BASE_DIR.glob("data_cleaned*.csv"))
    if not candidates:
        return None, None
    selected = candidates[0]
    try:
        return pd.read_csv(selected, sep=";", encoding="utf-8-sig"), selected.name
    except Exception as exc:
        return None, f"{selected.name}: {exc}"


@st.cache_data(show_spinner=False)
def run_pls_model(data: pd.DataFrame):
    X = data[PREDICTORS]
    y = data[TARGET]

    # Pengaturan mengikuti notebook: 80:20, random_state 42.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pls", PLSRegression(scale=False)),
    ])

    component_limit = min(len(PREDICTORS), len(X_train) - 1)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = {"pls__n_components": list(range(1, component_limit + 1))}

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_mean_squared_error",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(X_test).ravel()

    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
        "r2": r2_score(y_test, predictions),
        "best_n": int(search.best_params_["pls__n_components"]),
        # Ini mengikuti perhitungan sqrt(-best_score_) pada notebook.
        "cv_rmse_grid": np.sqrt(-search.best_score_),
        "train_n": len(X_train),
        "test_n": len(X_test),
    }

    results = pd.DataFrame({
        "Aktual Q15": y_test.to_numpy(),
        "Prediksi PLS": predictions,
    })
    results["Residual"] = results["Aktual Q15"] - results["Prediksi PLS"]

    cv_results = pd.DataFrame(search.cv_results_)
    fold_rmses = []
    for i in range(cv.get_n_splits()):
        fold_rmses.append(np.sqrt(-cv_results[f"split{i}_test_score"].to_numpy()))
    fold_rmses = np.asarray(fold_rmses)

    cv_table = pd.DataFrame({
        "Jumlah komponen": cv_results["param_pls__n_components"].astype(int),
        "Rata-rata RMSE CV": fold_rmses.mean(axis=0),
        "Std RMSE CV": fold_rmses.std(axis=0, ddof=1),
    }).sort_values("Jumlah komponen").reset_index(drop=True)

    # RMSE rata-rata antar-fold seperti ringkasan pada notebook.
    metrics["cv_rmse_mean_fold"] = float(
        cv_table.loc[cv_table["Jumlah komponen"] == metrics["best_n"], "Rata-rata RMSE CV"].iloc[0]
    )

    return metrics, results, cv_table


def make_histogram(series: pd.Series, name: str):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(series, bins="auto", color="#79A995", edgecolor="#FFFFFF", linewidth=1.1)
    ax.axvline(series.mean(), color="#D58B50", linestyle="--", linewidth=2,
               label=f"Rata-rata: {series.mean():.2f}")
    ax.axvline(series.median(), color="#385F78", linestyle=":", linewidth=2,
               label=f"Median: {series.median():.2f}")
    ax.set_title(f"Sebaran nilai {name}", loc="left", fontsize=12, fontweight="bold", color="#29483F")
    ax.set_xlabel("Nilai")
    ax.set_ylabel("Jumlah responden")
    ax.grid(axis="y", alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


# =========================================================
# SIDEBAR / NAVIGASI
# =========================================================
with st.sidebar:
    st.markdown("## 🌿 CERITA DATA")
    st.caption("Eksplorasi data & model prediksi")
    st.markdown("---")
    page = st.radio(
        "JELAJAHI DASHBOARD",
        ["Ringkasan", "Kenali Data", "Model PLS", "Hasil Prediksi", "Data Analisis"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("### Dataset")
    uploaded_file = st.file_uploader(
        "Pilih file CSV",
        type=["csv"],
        help="Gunakan file data_cleaned.csv dengan pemisah titik koma (;).",
    )
    st.markdown("---")
    st.caption("Model dan alur pemodelan mengikuti notebook analisis.")


# =========================================================
# BACA & VALIDASI DATA
# =========================================================
if uploaded_file is not None:
    try:
        df_raw = read_uploaded_csv(uploaded_file.getvalue())
        data_source = uploaded_file.name
    except Exception as exc:
        st.error(f"File CSV belum bisa dibaca. Detail: {exc}")
        st.stop()
else:
    df_raw, default_source = load_default_csv()
    if df_raw is None:
        st.warning("Dataset belum ditemukan.")
        st.info(
            "Letakkan **data_cleaned.csv** di folder yang sama dengan app.py, "
            "atau unggah file CSV melalui panel di sebelah kiri."
        )
        if default_source:
            st.error(f"Detail pembacaan file: {default_source}")
        st.stop()
    data_source = default_source

missing_cols = [col for col in REQUIRED_COLS if col not in df_raw.columns]
if missing_cols:
    st.error("Kolom yang dibutuhkan notebook belum lengkap: " + ", ".join(missing_cols))
    st.stop()

# Hanya Q1–Q10 dan Q15 yang digunakan. Kolom identitas tidak disentuh model.
analysis_raw = df_raw[REQUIRED_COLS].copy()
analysis_df = analysis_raw.copy()
for col in REQUIRED_COLS:
    analysis_df[col] = pd.to_numeric(analysis_df[col], errors="coerce")

invalid_numeric = {
    col: int((analysis_raw[col].notna() & analysis_df[col].isna()).sum())
    for col in REQUIRED_COLS
}
missing_before = analysis_df.isna().sum()
rows_before = len(analysis_df)
analysis_df = analysis_df.dropna(subset=REQUIRED_COLS).reset_index(drop=True)
dropped_rows = rows_before - len(analysis_df)

if len(analysis_df) < 10:
    st.error("Data valid kurang dari 10 baris. Model PLS belum dapat dijalankan dengan aman.")
    st.stop()

with st.spinner("Menyusun ringkasan dan menjalankan model PLS..."):
    metrics, results, cv_table = run_pls_model(analysis_df)

# =========================================================
# HEADER HALAMAN
# =========================================================
page_copy = {
    "Ringkasan": (
        "Melihat gambaran besarnya",
        "Mulai dari jumlah data, proses analisis, sampai temuan utama model dalam satu tampilan.",
    ),
    "Kenali Data": (
        "Kenali pola di dalam data",
        "Lihat sebaran jawaban, ringkasan statistik, dan hubungan linear antarvariabel yang dianalisis.",
    ),
    "Model PLS": (
        "Bagaimana model belajar?",
        "Telusuri alur PLS Regression, pemilihan komponen, dan cara membaca hasil evaluasinya.",
    ),
    "Hasil Prediksi": (
        "Seberapa dekat prediksinya?",
        "Bandingkan nilai aktual dengan prediksi, lalu amati residual untuk memahami kesalahan model.",
    ),
    "Data Analisis": (
        "Data yang masuk ke analisis",
        "Periksa variabel yang digunakan dan unduh salinan data analisis tanpa kolom identitas.",
    ),
}
hero_title, hero_subtitle = page_copy[page]
st.markdown(
    f"""
    <div class="hero">
        <div class="eyebrow">DATA EXPLORATION · PARTIAL LEAST SQUARES</div>
        <h1>{escape(hero_title)}</h1>
        <p>{escape(hero_subtitle)}</p>
        <span class="hero-pill">{rows_before:,} baris pada dataset aktif</span>
        <span class="hero-pill">10 prediktor · 1 target</span>
        <span class="hero-pill">PLS Regression</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 1. RINGKASAN
# =========================================================
if page == "Ringkasan":
    section("01 / snapshot", "Sekilas tentang dataset")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        card("Data yang dianalisis", f"{len(analysis_df):,}", "Responden dengan Q1–Q10 dan Q15 lengkap")
    with k2:
        card("Prediktor", "10 variabel", "Q1 sampai Q10")
    with k3:
        card("Variabel target", TARGET, "Nilai yang diprediksi oleh model")
    with k4:
        card("Data yang dikeluarkan", f"{dropped_rows:,}", "Baris dengan nilai kosong/tidak terbaca pada variabel model")

    section("02 / model highlight", "Temuan utama PLS Regression")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        card("Komponen terbaik", str(metrics["best_n"]), "Dipilih berdasarkan GridSearchCV")
    with m2:
        card("MAE testing", f"{metrics['mae']:.2f}", "Rata-rata selisih absolut prediksi")
    with m3:
        card("RMSE testing", f"{metrics['rmse']:.2f}", "Lebih sensitif terhadap kesalahan besar")
    with m4:
        card("R² testing", f"{metrics['r2']:.3f}", f"Menjelaskan {metrics['r2'] * 100:.2f}% variasi Q15")

    st.markdown(
        f"<div class='insight'><b>Inti ceritanya:</b> model memilih <b>{metrics['best_n']} komponen</b>. "
        f"Pada 30 data testing, prediksi rata-rata meleset sekitar <b>{metrics['mae']:.2f} satuan</b> "
        f"(MAE). Nilai R² sebesar <b>{metrics['r2']:.3f}</b> berarti model menjelaskan sekitar "
        f"<b>{metrics['r2'] * 100:.2f}% variasi Q15</b>. Jadi, model menangkap sebagian pola, "
        f"tetapi kemampuannya masih terbatas dan hasil prediksi perlu dibaca dengan hati-hati.</div>",
        unsafe_allow_html=True,
    )

    section("03 / perjalanan analisis", "Dari data mentah ke hasil prediksi")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        story_step("LANGKAH 01", "Pilih variabel", "Q1–Q10 menjadi prediktor. Q15 menjadi target. Kolom identitas tidak dimasukkan ke model.")
    with s2:
        story_step("LANGKAH 02", "Bagi data", f"Data dibagi menjadi {metrics['train_n']} baris training (80%) dan {metrics['test_n']} baris testing (20%).")
    with s3:
        story_step("LANGKAH 03", "Latih model", "StandardScaler berada di dalam pipeline, lalu PLS Regression diuji dengan 5-fold cross-validation.")
    with s4:
        story_step("LANGKAH 04", "Evaluasi", "Jumlah komponen dipilih dengan GridSearchCV. Kinerja akhir diperiksa pada data testing.")

    section("04 / profil target", "Seperti apa nilai Q15?")
    left, right = st.columns([1.25, 1])
    with left:
        fig = make_histogram(analysis_df[TARGET], TARGET)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        target_stats = analysis_df[TARGET].describe()
        p1, p2 = st.columns(2)
        with p1:
            card("Rata-rata", f"{target_stats['mean']:.2f}", "Nilai rata-rata Q15")
            card("Median", f"{target_stats['50%']:.2f}", "Nilai tengah Q15")
        with p2:
            card("Nilai minimum", f"{target_stats['min']:.0f}", "Nilai terendah")
            card("Nilai maksimum", f"{target_stats['max']:.0f}", "Nilai tertinggi")
        st.markdown(
            "<div class='warm-note'>Grafik ini membantu mengenali sebaran nilai target. "
            "Distribusi data bukan ukuran performa model; kemampuan prediksi tetap dilihat "
            "melalui MAE, RMSE, dan R² pada data testing.</div>",
            unsafe_allow_html=True,
        )

    with st.expander("Lihat pengaturan model yang digunakan"):
        config = pd.DataFrame({
            "Bagian": ["Prediktor", "Target", "Train-test split", "Random state", "Scaling", "Model", "Cross-validation", "Kriteria pemilihan"],
            "Pengaturan": ["Q1–Q10", "Q15", "80% training : 20% testing", "42", "StandardScaler", "PLSRegression (scale=False)", "5-fold KFold, shuffle=True, random_state=42", "RMSE terendah / neg_mean_squared_error"],
        })
        st.dataframe(config, hide_index=True, use_container_width=True)


# =========================================================
# 2. KENALI DATA
# =========================================================
elif page == "Kenali Data":
    section("01 / data profile", "Ringkasan statistik")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        card("Jumlah responden", f"{len(analysis_df):,}", "Data lengkap untuk variabel model")
    with d2:
        card("Rata-rata Q15", f"{analysis_df[TARGET].mean():.2f}", "Rata-rata variabel target")
    with d3:
        card("Median Q15", f"{analysis_df[TARGET].median():.2f}", "Nilai tengah target")
    with d4:
        card("Rentang Q15", f"{analysis_df[TARGET].min():g}–{analysis_df[TARGET].max():g}", "Dari nilai minimum ke maksimum")

    tab_dist, tab_stats, tab_corr = st.tabs(["📊 Sebaran jawaban", "📋 Statistik deskriptif", "🔗 Korelasi"])

    with tab_dist:
        st.markdown("#### Pilih variabel yang ingin dilihat")
        selected_variable = st.selectbox("Variabel", REQUIRED_COLS, index=REQUIRED_COLS.index(TARGET))
        left, right = st.columns([1.35, 1])
        with left:
            fig = make_histogram(analysis_df[selected_variable], selected_variable)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with right:
            chosen = analysis_df[selected_variable]
            card("Rata-rata", f"{chosen.mean():.2f}", f"Variabel {selected_variable}")
            card("Median", f"{chosen.median():.2f}", "Titik tengah distribusi")
            card("Standar deviasi", f"{chosen.std():.2f}", "Gambaran penyebaran nilai")
            card("Jumlah nilai unik", f"{chosen.nunique():,}", "Banyaknya nilai berbeda")
        st.caption("Sumbu vertikal menunjukkan jumlah responden pada setiap rentang nilai.")

    with tab_stats:
        st.markdown("#### Statistik untuk seluruh variabel model")
        stats = analysis_df[REQUIRED_COLS].describe().T
        stats = stats.rename(columns={
            "count": "Jumlah", "mean": "Rata-rata", "std": "Std. deviasi",
            "min": "Minimum", "25%": "Kuartil 1", "50%": "Median",
            "75%": "Kuartil 3", "max": "Maksimum",
        })
        st.dataframe(stats.round(3), use_container_width=True)
        st.markdown(
            "<div class='insight'><b>Cara membaca:</b> rata-rata menunjukkan pusat data, "
            "standar deviasi menggambarkan penyebaran, sedangkan kuartil membagi data "
            "menjadi empat bagian. Perhatikan juga rentang minimum–maksimum untuk melihat "
            "seberapa lebar variasi jawaban.</div>",
            unsafe_allow_html=True,
        )

    with tab_corr:
        st.markdown("#### Matriks korelasi Pearson")
        corr = analysis_df[REQUIRED_COLS].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(10.5, 7.2))
        image = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels(corr.index)
        ax.set_title("Hubungan linear antarvariabel", loc="left", fontsize=13,
                     fontweight="bold", color="#29483F", pad=14)
        for i in range(len(corr.index)):
            for j in range(len(corr.columns)):
                value = corr.iloc[i, j]
                if pd.notna(value):
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                            fontsize=7.5, color="#233B3A")
        fig.colorbar(image, ax=ax, label="Koefisien korelasi", shrink=.82)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        target_corr = corr[TARGET].drop(TARGET).dropna()
        target_corr = target_corr.reindex(target_corr.abs().sort_values(ascending=False).index)
        st.markdown("#### Variabel dengan korelasi absolut tertinggi terhadap Q15")
        corr_top = pd.DataFrame({
            "Variabel": target_corr.index,
            "Korelasi Pearson": target_corr.values,
            "Kekuatan absolut": target_corr.abs().values,
        }).head(5)
        st.dataframe(corr_top.round(3), hide_index=True, use_container_width=True)
        st.markdown(
            "<div class='warm-note'>Korelasi menunjukkan arah dan keeratan hubungan linear, "
            "bukan bukti sebab-akibat. Hasil korelasi juga berbeda dari koefisien atau "
            "komponen pada model PLS.</div>",
            unsafe_allow_html=True,
        )


# =========================================================
# 3. MODEL PLS
# =========================================================
elif page == "Model PLS":
    section("01 / model workflow", "Alur pemodelan sesuai notebook")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        story_step("01 · INPUT", "Q1–Q10", "Sepuluh variabel prediktor digunakan untuk memperkirakan satu target, yaitu Q15.")
    with c2:
        story_step("02 · SPLIT", "80 : 20", f"{metrics['train_n']} data untuk training dan {metrics['test_n']} data untuk testing.")
    with c3:
        story_step("03 · TRAINING", "PLS + scaling", "StandardScaler dan PLSRegression (scale=False) disusun dalam satu pipeline.")
    with c4:
        story_step("04 · VALIDATION", "5-fold CV", "GridSearchCV menguji 1–10 komponen dan memilih berdasarkan neg_mean_squared_error.")

    section("02 / performance", "Kinerja model pada data testing")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        card("MAE", f"{metrics['mae']:.4f}", "Rata-rata selisih absolut prediksi dan aktual")
    with m2:
        card("RMSE", f"{metrics['rmse']:.4f}", "Memberi bobot lebih besar pada kesalahan besar")
    with m3:
        card("R²", f"{metrics['r2']:.4f}", f"{metrics['r2'] * 100:.2f}% variasi Q15 dijelaskan model")
    with m4:
        card("Komponen terpilih", str(metrics["best_n"]), "Jumlah komponen dengan skor CV terbaik")

    st.markdown(
        f"<div class='insight'><b>Interpretasi R²:</b> nilai {metrics['r2']:.4f} menunjukkan bahwa "
        f"sekitar <b>{metrics['r2'] * 100:.2f}% variasi Q15</b> dapat dijelaskan oleh model "
        f"pada data testing. Sisanya belum dijelaskan oleh model ini. Nilai ini tidak berarti "
        f"akurasi prediksi sebesar {metrics['r2'] * 100:.2f}%.</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Apa arti masing-masing metrik?"):
        st.markdown(
            f"""
            **MAE — {metrics['mae']:.4f}**  
            Rata-rata jarak absolut antara nilai aktual dan prediksi. Pada data ini, prediksi
            rata-rata berbeda sekitar **{metrics['mae']:.2f} satuan** dari nilai Q15 sebenarnya.

            **RMSE — {metrics['rmse']:.4f}**  
            Mengukur kesalahan prediksi dan memberi penalti lebih besar pada kesalahan yang besar.
            RMSE yang lebih tinggi daripada MAE dapat mengindikasikan adanya beberapa kesalahan
            yang relatif besar.

            **R² — {metrics['r2']:.4f}**  
            Menggambarkan proporsi variasi Q15 yang dapat dijelaskan oleh model pada data testing.

            **RMSE cross-validation — {metrics['cv_rmse_grid']:.4f}**  
            Nilai ini dihitung dengan akar dari skor MSE rata-rata GridSearchCV dan mengikuti
            keluaran pada notebook.
            """
        )

    section("03 / component search", "Mengapa model memilih satu komponen?")
    left, right = st.columns([1.35, 1])
    with left:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.errorbar(
            cv_table["Jumlah komponen"],
            cv_table["Rata-rata RMSE CV"],
            yerr=cv_table["Std RMSE CV"],
            fmt="o-", color="#4D8B75", ecolor="#D7A16F",
            capsize=4, linewidth=2, markersize=6,
        )
        best_row = cv_table.loc[cv_table["Rata-rata RMSE CV"].idxmin()]
        ax.scatter(
            [best_row["Jumlah komponen"]], [best_row["Rata-rata RMSE CV"]],
            s=105, color="#D58B50", edgecolor="white", linewidth=1.3,
            zorder=5, label="RMSE rata-rata terendah",
        )
        ax.set_xlabel("Jumlah komponen")
        ax.set_ylabel("Rata-rata RMSE per fold")
        ax.set_title("Perbandingan error pada 5-fold CV", loc="left",
                     fontsize=12, fontweight="bold", color="#29483F")
        ax.set_xticks(cv_table["Jumlah komponen"])
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        card("Komponen terbaik", str(metrics["best_n"]), "RMSE rata-rata fold paling rendah")
        card("RMSE rata-rata fold", f"{metrics['cv_rmse_mean_fold']:.4f}", "Rata-rata dari RMSE pada setiap fold")
        card("RMSE GridSearchCV", f"{metrics['cv_rmse_grid']:.4f}", "Akar dari skor MSE gabungan CV")
        st.markdown(
            "<div class='warm-note'>Dua angka RMSE cross-validation dapat sedikit berbeda: "
            "yang satu adalah rata-rata RMSE dari masing-masing fold, sedangkan yang lain "
            "merupakan akar dari skor MSE rata-rata GridSearchCV. Keduanya memakai data "
            "validasi yang sama, tetapi cara agregasinya berbeda.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Rincian hasil pengujian komponen")
    st.dataframe(cv_table.round(4), hide_index=True, use_container_width=True)
    st.caption("Kolom Std RMSE CV menunjukkan variasi RMSE pada lima fold. Nilai lebih kecil berarti hasil antar-fold lebih konsisten.")


# =========================================================
# 4. HASIL PREDIKSI
# =========================================================
elif page == "Hasil Prediksi":
    section("01 / prediction check", "Aktual dibandingkan dengan prediksi")
    abs_error = results["Residual"].abs()
    closest_idx = abs_error.idxmin()
    largest_idx = abs_error.idxmax()
    a, b, c = st.columns(3)
    with a:
        card("Data testing", f"{len(results)} baris", "Data yang tidak digunakan saat training")
    with b:
        card("Kesalahan terkecil", f"{abs_error.loc[closest_idx]:.3f}", f"Pada baris testing ke-{closest_idx + 1}")
    with c:
        card("Kesalahan terbesar", f"{abs_error.loc[largest_idx]:.3f}", f"Pada baris testing ke-{largest_idx + 1}")

    st.markdown(
        "<div class='small-muted'>Garis diagonal pada grafik kiri menunjukkan prediksi ideal. "
        "Semakin dekat titik ke garis, semakin dekat prediksi dengan nilai aktual.</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(results["Aktual Q15"], results["Prediksi PLS"],
                   color="#4D8B75", edgecolor="white", linewidth=.7, alpha=.85, s=58)
        low = min(results["Aktual Q15"].min(), results["Prediksi PLS"].min())
        high = max(results["Aktual Q15"].max(), results["Prediksi PLS"].max())
        ax.plot([low, high], [low, high], "--", color="#D58B50", linewidth=2,
                label="Prediksi ideal")
        ax.set_xlabel("Nilai aktual Q15")
        ax.set_ylabel("Prediksi PLS")
        ax.set_title("Aktual vs Prediksi", loc="left", fontsize=12,
                     fontweight="bold", color="#29483F")
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(results["Prediksi PLS"], results["Residual"],
                   color="#6F93A5", edgecolor="white", linewidth=.7, alpha=.85, s=58)
        ax.axhline(0, linestyle="--", color="#D58B50", linewidth=2,
                   label="Residual = 0")
        ax.set_xlabel("Prediksi PLS")
        ax.set_ylabel("Residual (aktual − prediksi)")
        ax.set_title("Residual vs Prediksi", loc="left", fontsize=12,
                     fontweight="bold", color="#29483F")
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown(
        "<div class='insight'><b>Membaca residual:</b> residual positif berarti model memprediksi "
        "terlalu rendah; residual negatif berarti model memprediksi terlalu tinggi. "
        "Residual yang mendekati nol menunjukkan prediksi yang lebih dekat dengan nilai aktual.</div>",
        unsafe_allow_html=True,
    )

    section("02 / detail per responden", "Tabel nilai aktual, prediksi, dan residual")
    show_all = st.checkbox("Tampilkan semua baris data testing", value=True)
    if show_all:
        visible_results = results.copy()
    else:
        visible_results = results.head(10).copy()
    st.dataframe(visible_results.round(4), hide_index=True, use_container_width=True)
    st.download_button(
        "⬇ Unduh hasil prediksi (CSV)",
        data=results.to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_prediksi_pls.csv",
        mime="text/csv",
    )


# =========================================================
# 5. DATA ANALISIS
# =========================================================
elif page == "Data Analisis":
    section("01 / data used", "Variabel yang masuk ke model")
    st.markdown(
        "".join([f'<span class="tag">{col}</span>' for col in PREDICTORS]),
        unsafe_allow_html=True,
    )
    st.markdown('<span class="tag" style="background:#FBF0E5;color:#8B6039;border-color:#F0DDC8;">Target: Q15</span>',
                unsafe_allow_html=True)
    st.markdown(
        "<div class='insight'>Model hanya menggunakan <b>Q1–Q10</b> sebagai prediktor dan "
        "<b>Q15</b> sebagai target, sesuai notebook. Kolom seperti nama, email, NIM, fakultas, "
        "program studi, jenis kelamin, dan nomor WhatsApp tidak ditampilkan pada tabel ini "
        "serta tidak dimasukkan ke model.</div>",
        unsafe_allow_html=True,
    )

    section("02 / data quality", "Pemeriksaan kelengkapan variabel model")
    missing_report = pd.DataFrame({
        "Variabel": REQUIRED_COLS,
        "Nilai kosong sebelum pembersihan": [int(missing_before[col]) for col in REQUIRED_COLS],
        "Nilai nonnumerik yang diubah menjadi kosong": [invalid_numeric[col] for col in REQUIRED_COLS],
    })
    st.dataframe(missing_report, hide_index=True, use_container_width=True)
    st.caption(
        f"Data awal: {rows_before} baris. Baris yang tidak lengkap pada Q1–Q10 atau Q15 dikeluarkan: "
        f"{dropped_rows} baris. Data akhir untuk pemodelan: {len(analysis_df)} baris."
    )

    section("03 / data preview", "Pratinjau data analisis")
    preview_options = sorted(set([10, 20, 30, 50, 100, len(analysis_df)]))
    preview_options = [n for n in preview_options if n <= len(analysis_df)]
    if len(preview_options) == 1:
        rows_to_show = preview_options[0]
        st.caption(f"Menampilkan {rows_to_show} baris.")
    else:
        rows_to_show = st.select_slider(
            "Jumlah baris yang ditampilkan",
            options=preview_options,
            value=min(20, len(analysis_df)),
        )
    st.dataframe(analysis_df.head(rows_to_show), hide_index=True, use_container_width=True)
    st.download_button(
        "⬇ Unduh data analisis (CSV)",
        data=analysis_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="data_analisis_pls.csv",
        mime="text/csv",
    )


# =========================================================
# FOOTER
# =========================================================
st.markdown(
    f"""
    <div class="footer">
        <b>Cerita Data · PLS Regression</b><br>
        Sumber data: {escape(str(data_source))} &nbsp;·&nbsp;
        Analisis mengikuti notebook: Q1–Q10 → Q15
    </div>
    """,
    unsafe_allow_html=True,
)
